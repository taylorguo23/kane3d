"""Bound one private, named Colab computation on a Linux workstation.

Start this as a process, with one fresh workspace per allocation. There is
no scheduling or automatic reallocation. Session membership and spending
are read from the authenticated CLI. Only this session can be stopped.
A separate short-lived backstop watches the main process until closure.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def parse_usage(text):
    def field(label):
        pattern = rf"^{label}:\s*([0-9]+(?:\.[0-9]+)?)"
        found = re.findall(pattern, text, re.MULTILINE)
        if len(found) != 1:
            raise ValueError("Unrecognized usage report")
        return float(found[0])
    return dict(balance=field("Current balance"), rate=field("Usage rate"),
                active=int(field("Active assignments")))


def assignments(text):
    if "No active sessions found on server." in text:
        return {}
    rows = re.findall(r"^\[([^\]]+)\] (\S+) \| Hardware: (\S+)", text, re.MULTILINE)
    if not rows or text.count(" | Hardware: ") != len(rows):
        raise ValueError("Unrecognized session listing")
    if len({n for n,_,_ in rows}) != len(rows):
        raise ValueError("Ambiguous session names")
    return {n:dict(endpoint_sha256=hashlib.sha256(e.encode()).hexdigest(),gpu=g)
            for n,e,g in rows}


def save(path, data):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
    os.replace(tmp,path)


class Guard:
    def __init__(self,args):
        self.args = args
        self.folder = args.work.resolve()
        self.name = args.session
        self.cli = [str(args.cli.expanduser().resolve()),"--config",str(args.config.expanduser().resolve())]
        self.deadline = dt.datetime.fromisoformat(args.cutoff.replace("Z","+00:00")).timestamp()
        self.file = self.folder/"guard.json"
        if (not re.fullmatch(r"k3d-[a-z0-9-]{8,40}",self.name)
                or not 0 < args.reserve < args.limit or not math.isfinite(args.limit)):
            raise ValueError("Use a fresh unique session name and a bounded budget")

    def log(self,event,**kwargs):
        data = dict(utc=utc(),event=event,session=self.name,**kwargs)
        with (self.folder/"ledger.jsonl").open("a",encoding="utf8") as f:
            f.write(json.dumps(data,allow_nan=False)+"\n")
        print(data,flush=True)

    def cli_read(self,*argv,timeout=40):
        r = subprocess.run([*self.cli,*argv],capture_output=True,
                           timeout=timeout,text=True,stdin=subprocess.DEVNULL)
        if r.returncode:
            # Do not write tokens, proxy addresses, auth messages or raw CLI tracebacks.
            combined = (r.stdout+r.stderr).lower()
            reason = "cli_error"
            for key in ("capacity","not available","quota","expired","authorization","invalid","timeout"):
                if key in combined:
                    reason = key
                    break
            status = re.search(r"http (\d{3})", combined)
            self.log("cli_failure",command=argv[0],code=r.returncode,reason=reason,
                     http=int(status.group(1)) if status else None)
            raise RuntimeError(reason)
        return r.stdout

    def sessions(self):
        return assignments(self.cli_read("sessions"))

    def usage(self):
        return parse_usage(self.cli_read("usage"))

    def release(self, owner, baseline):
        for attempt in range(4):
            try:
                sessions = self.sessions()
                if self.name in sessions:
                    if owner is not None and sessions[self.name] != owner:
                        self.log("identity_changed")
                        return
                    self.log("closing",attempt=attempt)
                    self.cli_read("stop","-s",self.name,timeout=50)
                    time.sleep(3)
                    sessions = self.sessions()
                usage = self.usage()
                absence = self.name not in sessions and (owner is None or owner not in sessions.values())
                if absence and usage["active"] == 0 and not sessions:
                    data=dict(session_name=self.name,utc=utc(),owner=owner,released=True,
                              sessions_before=[],sessions_after=[],usage_before=baseline,usage_after=usage,
                              usage_delta_cu=round(baseline["balance"]-usage["balance"],4))
                    save(self.folder/"receipt.json",data)
                    self.log("closed",**{k:v for k,v in data.items() if k!="utc"})
                    return
                if absence and sessions and self.name not in sessions and not any(n=="?" for n in sessions):
                    data = dict(session_name=self.name,utc=utc(),owner=owner,released=True,
                                sessions_before=[],sessions_after=list(sessions),
                                usage_before=baseline,usage_after=usage,account_shared=True,
                                usage_delta_cu=round(baseline["balance"]-usage["balance"],4))
                    save(self.folder/"receipt.json",data)
                    self.log("other_assignments_present",count=len(sessions))
                    return
            except Exception as exc:
                self.log("release_retry",error=type(exc).__name__)
                if owner is not None:
                    # A successful creation established the unique task alias.
                    # If only listing fails, the scoped alias is still available.
                    try:
                        self.cli_read("stop","-s",self.name)
                    except Exception:
                        pass
            time.sleep(6+4*attempt)
        self.log("release_unconfirmed")

    def backstop(self):
        while not (self.folder/"receipt.json").exists():
            row = json.loads(self.file.read_text(encoding="utf8"))
            if time.time() > min(row["safety_stop"],self.deadline+90):
                self.log("backstop")
                self.release(row.get("owner"),row["baseline"])
                return
            time.sleep(20)

    def run(self):
        self.folder.mkdir(parents=True,exist_ok=False)
        if self.deadline-time.time() < 480:
            raise ValueError("Budget window is too short")
        sessions, before = self.sessions(), self.usage()
        self.log("preflight",assignments=len(sessions),**before)
        if sessions or before["active"] or before["rate"] or before["balance"] < self.args.limit:
            raise RuntimeError("Require idle account and a known sufficient balance")
        start = time.time()
        row = dict(baseline=before,session=self.name,cutoff=self.args.cutoff,requested=self.args.gpu,
                   limit=self.args.limit,reserve=self.args.reserve,safety_stop=start+300,
                   pid=os.getpid(),started=utc())
        save(self.file,row)
        child = subprocess.Popen([sys.executable,"-B",str(Path(__file__).resolve()),*sys.argv[1:],"--backstop"],
                                 stdin=subprocess.DEVNULL,start_new_session=True)
        self.log("guard_ready",backstop_pid=child.pid)
        owner = None
        try:
            self.log("requesting",gpu=self.args.gpu,high_memory=self.args.high_memory)
            self.cli_read("new","-s",self.name,"--gpu",self.args.gpu,
                          *(["--high-mem"] if self.args.high_memory else []),timeout=145)
            for _ in range(3):
                sessions = self.sessions()
                if self.name in sessions:
                    owner = sessions[self.name]
                    break
                time.sleep(4)
            if owner is None or self.args.gpu.upper() != owner["gpu"].upper():
                raise RuntimeError("Missing or unexpected device assignment")
            self.log("assigned",**owner)
            row["owner"] = owner
            save(self.file,row)
            retries, high_rate = 0,0.
            while not (self.folder/"finish").exists():
                try:
                    usage = self.usage()
                    now = time.time()
                    if usage["active"] != 1 or usage["rate"] <= 0.:
                        if now-start < 150 and usage["active"] <= 1 and retries < 3:
                            retries += 1
                            time.sleep(6)
                            continue
                        self.log("meter_unusable",**usage)
                        return
                    observed = self.sessions()
                    if observed.get(self.name) != owner or len(observed) != 1:
                        self.log("session_changed",count=len(observed))
                        return
                    retries = 0
                    high_rate = max(high_rate,usage["rate"])
                    charged = before["balance"]-usage["balance"]
                    conservative = max(charged, (now-start)*(high_rate+.01)/3600.)
                    left = max(0.,self.args.limit-self.args.reserve-conservative)
                    stop = min(self.deadline, now+left*3600/(high_rate+.01))
                    row.update(usage=usage,estimated_upper_cu=conservative,utc=utc(),
                               stop=stop,safety_stop=min(stop+30,now+300))
                    save(self.file,row)
                    self.log("usage",**usage,delta=charged,estimated_upper_cu=conservative,stop=stop)
                    if stop <= now+95:
                        return
                    for _ in range(18):
                        if (self.folder/"finish").exists():
                            return
                        time.sleep(5)
                except Exception as exc:
                    retries += 1
                    self.log("guard_error",error=type(exc).__name__)
                    if retries >= 2:
                        return
                    time.sleep(8)
        except Exception as exc:
            self.log("request_or_monitor_failure",error=type(exc).__name__)
            raise
        finally:
            self.release(owner,before)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cli",type=Path,required=True)
    ap.add_argument("--config",type=Path,required=True)
    ap.add_argument("--work",type=Path,required=True)
    ap.add_argument("--session",required=True)
    ap.add_argument("--gpu",choices=["A100","G4","L4","H100","T4"],required=True)
    ap.add_argument("--limit",type=float,required=True)
    ap.add_argument("--reserve",type=float,required=True)
    ap.add_argument("--cutoff",required=True)
    ap.add_argument("--backstop",action="store_true")
    ap.add_argument("--high-memory",action="store_true")
    os.umask(0o077)
    a = ap.parse_args()
    guard = Guard(a)
    if a.backstop:
        guard.backstop()
    else:
        guard.run()
