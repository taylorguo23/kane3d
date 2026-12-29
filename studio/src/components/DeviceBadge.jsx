import React, { useEffect, useState } from "react";
import { fetchHardware } from "../api/studioClient.js";

function formatAtoms(n) {
  if (!Number.isFinite(n)) return "n/a";
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(0)}k`;
  return String(n);
}

function describeDevice(hw) {
  if (hw.gpu) return `${hw.gpu.name}, ${(hw.gpu.free_mib / 1024).toFixed(1)} GiB free`;
  return `CPU, ${hw.host.cpu_count} cores, ${hw.host.ram_gib.toFixed(1)} GiB RAM`;
}

export default function DeviceBadge() {
  const [hardware, setHardware] = useState(null);
  const [devices, setDevices] = useState(["auto", "cpu"]);
  const [selected, setSelected] = useState("auto");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    fetchHardware().then((hw) => {
      if (cancelled) return;
      setHardware(hw);
      if (hw) {
        setDevices(hw.selectable_devices);
        setSelected(hw.requested);
      }
      setLoading(false);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  const handleChange = async (event) => {
    const device = event.target.value;
    setSelected(device);
    setLoading(true);
    setHardware(await fetchHardware(device));
    setLoading(false);
  };

  if (!hardware && !loading) {
    return (
      <div className="device-badge offline" title="No kane3d studio backend. Showing the bundled offline catalog.">
        <span className="status-dot" />
        Offline bundle
      </div>
    );
  }

  const tooltip = hardware
    ? [
        hardware.budget.basis_note,
        "Read-only estimate. The server device is fixed at startup (kane3d studio --device).",
        ...hardware.warnings,
      ].join("\n")
    : "Resolving compute device";

  return (
    <div className="device-badge" title={tooltip}>
      <span className={`status-dot${hardware ? " live" : ""}`} aria-label={hardware ? "Live kane3d API" : "Connecting"} />
      <select
        className="device-select"
        aria-label="Compute device"
        value={selected}
        onChange={handleChange}
        disabled={loading}
      >
        {devices.map((d) => (
          <option key={d} value={d}>
            {d}
          </option>
        ))}
      </select>
      {hardware ? (
        <span className="device-summary">
          <span className="device-name">{describeDevice(hardware)}</span>
          <span className="device-budget">
            ~{formatAtoms(hardware.budget.max_kpm_active_atoms)} KPM atoms (estimate)
          </span>
        </span>
      ) : (
        <span className="device-summary">Probing device</span>
      )}
    </div>
  );
}
