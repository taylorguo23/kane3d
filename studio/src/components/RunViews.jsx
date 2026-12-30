import React from "react";
import { number, RunChart } from "./RunCharts.jsx";

export const CAGE = "continuum_kane8_cage";
const MODELS = {
  perovskite_cspbbr3_cube: "Perovskite nanocube · Atomistic tight binding",
  perovskite_cspbbr3_sl: "Perovskite superlattice · Tight binding at Γ",
  disordered_cqd_film: "Disordered film · Density of states",
  trap_qd_supercrystal: "Trap supercrystal · Density of states",
  [CAGE]: "8-band Kane · Band structure, density and absorption",
  qdsl_3d_necked: "3D superlattice · Tight binding at Γ",
  qdsl_2d_square: "Square array · Tight binding at Γ",
  qdsl_2d_honeycomb: "Honeycomb array · Tight binding at Γ",
  core_shell_cdse_zns: "Core/shell dot · Atomistic tight binding",
  single_qd_hgte: "Single dot · Atomistic tight binding",
};
const when = (run) => new Date(run.created).toLocaleString();
const short = (run) => run.id.slice(0, 8);
const human = (name) => name.replaceAll("_", " ");
const isWarning = (r) => r.notes.some((n) => /^warning/i.test(n)) || r.diagnostics.loop2_passed === false;

function describe(run) {
  const p = run.params;
  if (p.n_uc) return p.material + " · " + p.n_uc + " unit cells per edge";
  if (p.cube_n_pb) return p.material + " · " + p.cube_n_pb + " Pb planes · " + (run.gap_cells ?? p.gap_cells) + (run.gap_cells != null ? " cell gap" : " cell gap requested");
  if (p.polydispersity_sigma != null) return [p.pair || "HgTe/CdTe", "σ = " + p.polydispersity_sigma,
    "seed " + p.seed, p.trap_dot_scale && p.trap_dot_scale + "× trap"].filter(Boolean).join(" · ");
  return run.preset_id === CAGE
    ? [p.morphology, p.a_nm + " nm", "M = " + p.pw_cutoff_M].join(" · ")
    : [p.vacuum_pores && p.material?.includes("/") ? p.material.split("/")[0] + " in vacuum" : p.material || p.pair, p.core_diameter_nm + " nm", p.neck_diameter_nm != null && p.neck_diameter_nm + " nm neck",
       p.shell_thickness_nm != null && p.shell_thickness_nm + " nm shell"].filter(Boolean).join(" · ");
}

function download(name, mime, data) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([data], { type: mime }));
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 30000);
}

// One long-form table. Every row carries the quantity and its coordinate system.
function csv(run) {
  const r = run.result;
  const rows = [["run_id", "quantity", "index", "kx", "ky", "kz", "x_nm", "y_nm", "energy_eV", "value", "unit"]];
  const add = (q, i, v, unit, e = "", k = ["","",""], x = "", y = "") =>
    rows.push([run.id, q, i, ...k, x, y, e, v, unit]);
  r.metrics.forEach((m, i) => add(m.label, i+1, m.value, m.unit));
  r.dos?.values.forEach((v,i) => add("DOS", i+1, v, r.dos.label, r.dos.energy_eV[i]));
  r.levels_eV?.forEach((e, i) => add("level", i+1, e, "eV", e));
  r.bands?.energies_eV.forEach((row, j) => row.forEach((e,i) =>
    add("band", i+1, e, "eV", e, r.bands.k_frac[j])));
  r.optics?.values.forEach((v,i) => add("absorption", i+1, v, r.optics.label, r.optics.energy_eV[i]));
  r.transitions?.forEach((t,i) => add("transition", i+1, t.strength, "(eV Å)²", t.energy_eV));
  if (r.density) {
    const { values, extent_nm: [x0,x1,y0,y1], label } = r.density;
    values.forEach((row,i) => row.forEach((v,j) =>
      add("density", i*row.length+j+1, v, label, "", undefined,
        x0+(x1-x0)*(j+.5)/row.length, y0+(y1-y0)*(i+.5)/values.length)));
  }
  return rows.map((row) => row.map((v) => typeof v === "string"
    ? '"' + v.replaceAll('"', '""') + '"' : v).join(",")).join("\r\n") + "\r\n";
}

export function RunBar({ runs, inStudio, presetId, params, live, loading, sceneError, onExample }) {
  const { active, starting, start, cancel, error, dismiss } = runs;
  const model = MODELS[presetId];
  const issue = !model ? "Preview only. Choose a supported model to calculate a spectrum."
    : presetId === CAGE && params.pw_cutoff_M > 4 ? "Choose cutoff M = 3 or 4 for a desktop run."
    : params.morphology === "triple_neck" && params.xbar > 0.648
      ? "Triple neck requires a barrier fraction of 0.60 or less on this slider."
    : params.cube_n_pb > 4 ? "Select 3 or 4 Pb planes for a desktop run."
    : loading ? "Updating geometry…" : sceneError ? "Preview only · " + sceneError
    : !live ? "Preparing the local scene. If this persists, check inputs or reconnect." : null;
  return <>
    {error && <div role="alert" className="run-warning run-row">{error}<button className="btn" onClick={dismiss}>Dismiss</button></div>}
    {active ? <div className="run-bar active-run">
      <div className="run-caption">
        <strong role="status">{active.message}</strong>
        <span>{describe(active)} · CPU · {active.elapsed_s.toFixed(1)} s</span>
      </div>
      <progress value={active.progress} max="100" aria-label="Solver progress" />
      <b className="mono">{active.progress}%</b>
      <button type="button" className="btn stop-run" disabled={active.status === "cancelling"} onClick={cancel}>Cancel</button>
    </div> : inStudio &&
      <div className="run-bar">
        <div className="run-caption">
          <span className="run-kicker">CPU SIMULATION</span>
          <strong>{issue || model}</strong>
        </div>
        {presetId !== CAGE && <button className="btn" onClick={onExample}>Try band structure</button>}
        <button type="button" className="btn btn-primary run-start" disabled={!!issue || starting}
                onClick={() => start(presetId, params)}>
          <svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path d="M3 1L15 8L3 15Z" fill="currentColor"/></svg>
          {starting ? "Starting…" : "Run Simulation"}
        </button>
      </div>}
  </>;
}

function Properties({ title, data }) {
  return <details className="run-details"><summary>{title}</summary>
    <dl>{Object.entries(data).map(([key,v]) => <React.Fragment key={key}>
      <dt>{human(key)}</dt><dd>{typeof v === "object" ? JSON.stringify(v) : String(v)}</dd>
    </React.Fragment>)}</dl>
  </details>;
}

function Empty({ title, message, onStudio }) {
  return <div className="run-empty panel"><h2>{title}</h2><p>{message}</p>
    <button className="btn btn-primary" onClick={onStudio}>Open 3D Studio</button></div>;
}

export function Results({ runs, onStudio, onRestore, onHistory }) {
  const { selected: run, comparison: other, active } = runs;
  if (!run) return <Empty title={active ? "Calculation in progress" : "Ready for your first run"}
    message={active ? "The results will open here automatically." : "Choose a structure in Studio and click Run Simulation."} onStudio={onStudio} />;
  const r = run.result;
  const base = "Kane3D-" + short(run);
  const warned = r && (isWarning(r) || run.warning);
  return <section className="run-results">
    <div className="run-heading run-row">
      <div>
        <span className="run-kicker">{run.status} · {when(run)} · CPU · {run.elapsed_s.toFixed(1)} s · #{short(run)}</span>
        <h1>{r?.title || describe(run)}</h1>
        {r && <span>{describe(run)}</span>}
      </div>
      <div className="run-actions">
        <button className="btn" onClick={() => onRestore(run)}>Edit inputs</button>
        {r && <>
          <button className="btn" onClick={() => download(base+".csv","text/csv;charset=utf-8",csv(run))}>↓ CSV</button>
          <button className="btn" onClick={() => download(base+".json","application/json",JSON.stringify(run,null,2))}>↓ JSON</button>
          <button className="btn btn-primary" onClick={() => window.print()}>Print / Save PDF</button>
        </>}
      </div>
    </div>
    {run.storage_error && <p role="alert" className="run-warning">{run.storage_error}</p>}
    {!r && <p role="alert" className="run-warning">{run.message} · No numerical results were saved.</p>}
    {warned && <div role="alert" className="run-warning"><strong>Check numerical quality</strong>
      {r.diagnostics.occupation_matched === false && <div>Filling is unresolved. The solver has withheld the gap and optical transitions.</div>}
      {r.notes.filter((n) => /^warning/i.test(n) || r.warnings?.includes(n)).map((n) => <div key={n}>{n}</div>)}</div>}
    {r && <>
      <div className="run-metrics">{r.metrics.map((m) => <div key={m.label}>
        <span>{m.label}</span><strong>{number(m.value)} <small>{m.unit}</small></strong>
      </div>)}</div>
      {other && <div className="run-compare panel">
        <div className="run-row"><h3>Compared with #{short(other)} · {describe(other)}</h3>
          <button className="btn" onClick={runs.clearComparison}>Close comparison</button></div>
        <p>{when(other)} · {other.title}</p>
        {other.warning && <p className="run-warning">The comparison run has a numerical warning. Review its diagnostics before interpreting differences.</p>}
        <table><thead><tr><th>Quantity</th><th>#{short(run)}</th><th>#{short(other)}</th><th>Difference</th></tr></thead>
        <tbody>{r.metrics.map((m) => {
          const prev = other.metrics.find((v) => v.label === m.label && m.unit === v.unit);
          return prev && <tr key={m.label}><td>{m.label} {m.unit}</td><td>{number(m.value)}</td>
            <td>{number(prev.value)}</td><td>{number(m.value-prev.value)}</td></tr>;
        })}</tbody></table>
        <Properties title="Comparison inputs" data={other.params} />
      </div>}
      <div className="run-plots">
        {r.bands && <RunChart id={run.id} kind="bands" title="Band structure" data={r.bands}
          caption="Points show computed energies. Lines join sorted levels without tracking band identity." />}
        {r.optics && <RunChart id={run.id} kind="optics" title="Optical absorption" data={r.optics}
          caption="Γ transitions · x polarization · 15 meV Gaussian broadening" />}
        {r.dos && <RunChart id={run.id} kind="dos" title="Density of states" data={r.dos}
          caption={r.dos.label + " · A broadened estimate cannot resolve individual eigenvalues."} />}
        {r.levels_eV && <RunChart id={run.id} kind="levels" title="Energy levels" data={r.levels_eV}
          caption={r.bands ? "Γ eigenvalues near 70 meV" : "Computed eigenvalues in the selected energy window"} />}
        {r.density && <RunChart id={run.id} kind="density" title="Wavefunction density"
          data={r.density} caption={r.density.label} />}
      </div>
      {r.levels_eV && <details className="run-details"><summary>Level energies · eV</summary>
        <ol className="energy-list">{r.levels_eV.map((e,i) => <li key={i}>{e.toFixed(8)}</li>)}</ol>
      </details>}
      {!!r.transitions?.length && <details className="run-details" open>
        <summary>Optical transitions · {r.transitions.length}</summary>
        <table><thead><tr><th>Transition energy (eV)</th><th>Summed strength (eV Å)²</th></tr></thead>
          <tbody>{r.transitions.map((t,i) => <tr key={i}><td>{number(t.energy_eV)}</td><td>{number(t.strength)}</td></tr>)}</tbody>
        </table>
      </details>}
      <div className="run-notes">
        <h3>Interpretation and limits</h3>
        {r.notes.filter((n) => !/^warning/i.test(n) && !r.warnings?.includes(n)).map((n) => <p key={n}>{n}</p>)}
      </div>
    </>}
    <Properties title={"Solver inputs · " + run.preset_id} data={run.params} />
    {r && <Properties title="Numerical diagnostics" data={r.diagnostics} />}
    <div className="run-row run-foot">
      <span>Kane3D {run.version} · {run.id}</span>
      <button className="btn" onClick={onHistory}>Open history to compare</button>
    </div>
  </section>;
}

export function History({ runs, onStudio, onRestore }) {
  const { page, refresh, selected } = runs;
  return <section className="run-results">
    <div className="run-heading run-row">
      <div><h1>Simulation history</h1><p>Saved on this computer. Reopen a run without recalculating it.</p></div>
      <button className="btn" onClick={() => refresh()}>Refresh</button>
    </div>
    {selected?.result && <p>Compare runs from the same preset with <b>#{short(selected)} · {describe(selected)}</b>.</p>}
    {!page.runs.length && <Empty title="No saved runs" message="Completed, cancelled and failed runs appear here." onStudio={onStudio} />}
    {page.runs.map((run) => {
      const m = run.metrics?.[0];
      const compare = selected?.result && m && selected.id !== run.id &&
        selected.preset_id === run.preset_id && selected.model === run.model &&
        selected.params.material === run.params.material && selected.params.pair === run.params.pair &&
        selected.params.material_preset === run.params.material_preset;
      return <article key={run.id} className="history-item run-row">
        <div>
          <span className="run-kicker">{run.status} · {when(run)} · {run.elapsed_s.toFixed(1)} s · #{short(run)}</span>
          <h3>{describe(run)}{run.warning ? " · Review numerical checks" : ""}</h3>
          <span>{m ? m.label + "  " + number(m.value) + " " + m.unit : run.message}</span>
        </div>
        <div className="run-actions">
          {compare && <button className="btn" onClick={() => runs.open(run.id,true)}>Compare</button>}
          <button className="btn" onClick={() => onRestore(run)}>Edit inputs</button>
          <button className="btn btn-primary" onClick={() => runs.open(run.id)}>Open</button>
        </div>
      </article>;
    })}
    <div className="run-actions">
      {page.offset > 0 && <button className="btn" onClick={() => refresh(page.offset-25)}>Newer runs</button>}
      {page.more && <button className="btn" onClick={() => refresh(page.offset+25)}>Older runs</button>}
    </div>
  </section>;
}
