import { useCallback, useEffect, useRef, useState } from "react";

async function request(path, body) {
  const opts = {
    headers: { "X-Kane3D-Studio": "1", "Content-Type": "application/json" },
    signal: AbortSignal.timeout(12000),
    cache: "no-store",
  };
  if (body) Object.assign(opts, { method: "POST", body: JSON.stringify(body) });
  const res = await fetch("/api/runs" + path, opts);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Request failed");
  return data;
}

const pending = (run) => ["running", "cancelling"].includes(run?.status);

export function useRuns(setTab) {
  const [page, setPage] = useState({ runs: [], offset: 0 });
  const [active, setActive] = useState(null);
  const [selected, setSelected] = useState(null);
  const [comparison, setComparison] = useState(null);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState("");
  const loadIndex = useRef(0);
  const selectedIndex = useRef(0);
  const showError = (e) => setError(e instanceof TypeError || e instanceof SyntaxError
    ? "Cannot reach the local solver. Open Studio from the launcher and refresh."
    : e.message);

  const open = useCallback(async (id, compare = false) => {
    const seq = ++selectedIndex.current;
    try {
      const run = await request("/" + id);
      if (seq !== selectedIndex.current) return;
      setComparison(compare ? selected : null);
      setSelected(run);
      setError("");
      setTab("results");
      window.scrollTo(0, 0);
    } catch (e) { showError(e); }
  }, [selected, setTab]);

  const refresh = useCallback(async (offset = 0, initial = false) => {
    const seq = ++loadIndex.current;
    try {
      const list = await request("?offset=" + offset);
      if (seq !== loadIndex.current) return;
      setPage({ ...list, offset });
      if (list.active) setActive(list.active);
      if (initial && !list.active) {
        const recent = list.runs.find((r) => r.status === "completed");
        if (recent && !selectedIndex.current) {
          const run = await request("/" + recent.id);
          if (!selectedIndex.current && seq === loadIndex.current) setSelected(run);
        }
      }
    } catch (e) { if (seq === loadIndex.current) showError(e); }
  }, []);

  useEffect(() => { refresh(0, true); }, [refresh]);

  useEffect(() => {
    if (!active) return;
    let stopped = false;
    let timer;
    async function poll() {
      try {
        const run = await request("/" + active.id);
        if (stopped) return;
        setError("");
        if (!pending(run)) {
          ++selectedIndex.current;
          setSelected(run);
          setComparison(null);
          setActive(null);
          setTab("results");
          window.scrollTo(0, 0);
          refresh();
          return;
        }
        setActive(run);
      } catch (e) {
        if (stopped) return;
        showError(e);
      }
      timer = setTimeout(poll, 600);
    }
    timer = setTimeout(poll, 250);
    return () => { stopped = true; clearTimeout(timer); };
  }, [active?.id, refresh, setTab]);

  const start = async (preset_id, params) => {
    if (active || starting) return;
    ++loadIndex.current;
    ++selectedIndex.current;
    setError("");
    setStarting(true);
    try {
      const run = await request("", { preset_id, params });
      setActive(run);
      window.scrollTo(0, 0);
    } catch (e) {
      showError(e);
      refresh();
    } finally { setStarting(false); }
  };
  const cancel = async () => {
    try {
      const state = await request("/" + active.id + "/cancel", {});
      setActive((prev) => prev?.id === state.id ? state : prev);
    } catch (e) { showError(e); }
  };
  return { page, active, selected, comparison, starting, error, start, open, refresh,
    cancel, dismiss: () => setError(""), clearComparison: () => setComparison(null) };
}
