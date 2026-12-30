import React, { useEffect, useRef } from "react";

export function number(value) {
  if (typeof value !== "number") return String(value);
  return Number(value.toPrecision(6)).toString();
}

const colors = ["#08776c", "#325ca8", "#a14f12", "#8754a7"];
const w = 660, h = 360;
const left = 90, right = 625, top = 42, bottom = 305;

function line(ctx, x, y, u, v, color = "#dee6ed", width = 1) {
  ctx.beginPath();
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.moveTo(x, y);
  ctx.lineTo(u, v);
  ctx.stroke();
}
function text(ctx, s, x, y, align = "left", color = "#415575") {
  ctx.fillStyle = color;
  ctx.textAlign = align;
  ctx.fillText(s, x, y);
}
function tick(x) {
  return Number(x.toPrecision(4)).toString();
}
function scale(ctx, values, unit, zeroBase = false) {
  const lo = Math.min(...values), hi = Math.max(...values);
  const padding = (hi - lo) * 0.08 || 0.005;
  const min = zeroBase && lo >= 0 ? 0 : lo - padding;
  const span = hi + padding - min;
  const y = (v) => bottom - (v - min) * (bottom - top) / span;
  text(ctx, unit, left, 23);
  for (let i = 0; i <= 5; i++) {
    const value = min + span * i / 5;
    line(ctx, left, y(value), right, y(value));
    text(ctx, tick(value), left - 10, y(value) + 5, "right");
  }
  return y;
}
function levels(ctx, energies) {
  const y = scale(ctx, energies, "Energy (eV)");
  text(ctx, "Eigenstate index", (left + right) / 2, 350, "center");
  const stride = (right - left) / energies.length;
  energies.forEach((value, i) => {
    const x = left + (i + 0.5) * stride;
    line(ctx, x, bottom, x, y(value), "#dbeae8");
    line(ctx, x - stride * .4, y(value), x + stride * .4, y(value), colors[0], 4);
    if (energies.length <= 20 || i % 4 === 0) text(ctx, i + 1, x, bottom + 20, "center");
  });
}
function bands(ctx, data) {
  const { k_frac: points, k_labels: labels, energies_eV: energy } = data;
  const y = scale(ctx, energy.flat(), "Energy (eV)");
  const path = [0];
  for (let i = 1; i < points.length; i++) {
    path.push(path[i - 1] + Math.hypot(...points[i].map((v, j) => v - points[i - 1][j])));
  }
  const x = (i) => left + (right - left) * path[i] / path.at(-1);
  labels.forEach((label, i) => {
    if (!label) return;
    line(ctx, x(i), top, x(i), bottom, "#b6c7d8");
    text(ctx, label === "G" ? "Γ" : label, x(i), bottom + 22, "center");
  });
  energy.forEach((row, i) => row.forEach((v, j) => {
    const color = colors[Math.floor(j / 2) % colors.length];
    if (i) line(ctx, x(i-1), y(energy[i-1][j]), x(i), y(v), color, 1.6);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(x(i), y(v), 2.5, 0, 2 * Math.PI);
    ctx.fill();
  }));
}
function optics(ctx, data, axis = "Photon energy (eV)") {
  const { energy_eV: energies, values, label } = data;
  const y = scale(ctx, values, label, true);
  const min = energies[0], max = energies.at(-1);
  const x = (i) => left + (right - left) * (energies[i] - min) / (max - min);
  for (let i = 0; i <= 5; i++) {
    text(ctx, tick(min + (max - min)*i/5), left+(right-left)*i/5, bottom + 20,"center");
  }
  text(ctx, axis, (left + right)/2, 350, "center");
  values.forEach((v, i) => {
    if (i) line(ctx, x(i-1), y(values[i-1]), x(i), y(v), colors[1], 2);
  });
}
function density(ctx, data) {
  const { values, extent_nm: [x0,x1,y0,y1] } = data;
  const maximum = Math.max(...values.flat()) || 1;
  const s = Math.min(395 / (x1-x0), 263 / (y1-y0));
  const dx = (x1-x0) * s, dy = (y1-y0) * s, x = 255 - dx/2, y = 170 - dy/2;
  const palette = [[16,28,64],[34,85,132],[20,150,149],[107,202,151],[255,227,115]];
  function color(t) {
    const v = Math.max(0, Math.min(1, t)) * 4;
    const j = Math.min(3, Math.floor(v));
    return "rgb(" + palette[j].map((a,k) => Math.round(a + (palette[j+1][k]-a)*(v-j))).join(",") + ")";
  }
  const a = dx / values[0].length, b = dy / values.length;
  values.forEach((row,i) => row.forEach((value,j) => {
    ctx.fillStyle = color(value / maximum);
    ctx.fillRect(x + a*j, y + dy - (i+1)*b, a+.3, b+.3);
  }));
  for (let i=0;i<=4;i++) {
    text(ctx, tick(x0+(x1-x0)*i/4), x+dx*i/4, y+dy+22,"center");
    text(ctx, tick(y0+(y1-y0)*i/4), x-10, y+dy-dy*i/4+5,"right");
  }
  text(ctx, "x (nm)", 255, 350,"center");
  text(ctx, "y (nm)", x-10, y-15,"right");
  text(ctx, "Density", 487, 42);
  for (let i=0;i<225;i++) {
    ctx.fillStyle = color(1-i/224);
    ctx.fillRect(487, 60+i, 18, 1);
  }
  for (let i=0;i<=4;i++) text(ctx, tick(maximum*(4-i)/4),514,65+i*56);
}
const plots = { levels, bands, density, optics, dos: (ctx, data) => optics(ctx, data, "Energy (eV)") };

export function RunChart({ id, kind, title, data, caption }) {
  const ref = useRef(null);
  useEffect(() => {
    const ctx = ref.current.getContext("2d");
    ctx.setTransform(2,0,0,2,0,0);
    ctx.fillStyle = "#fff";
    ctx.fillRect(0,0,w,h);
    ctx.font = "15px system-ui, sans-serif";
    plots[kind](ctx, data);
  }, [kind, data]);
  const exportImage = () => {
    const output = document.createElement("canvas");
    output.width = 2*w;
    output.height = 2*(h+119);
    const ctx = output.getContext("2d");
    ctx.scale(2,2);
    ctx.fillStyle = "#fff";
    ctx.fillRect(0,0,w,h+119);
    ctx.drawImage(ref.current, 0, 48, w, h);
    ctx.font = "bold 18px system-ui, sans-serif";
    text(ctx, title, 20, 31);
    ctx.font = "14px system-ui, sans-serif";
    text(ctx, "Kane3D  /  " + id.slice(0,8), w-20, 31, "right");
    ctx.fillStyle = "#40516c";
    ctx.textAlign = "left";
    ctx.fillText(caption, 20, h+85, w-40);
    const link = document.createElement("a");
    link.download = "Kane3D-" + id.slice(0,8) + "-" + kind + ".png";
    link.href = output.toDataURL("image/png");
    link.click();
  };
  return <figure className="run-chart">
    <div className="run-row"><h3>{title}</h3><button className="btn" onClick={exportImage} aria-label={"Export " + title + " PNG"}>↓ PNG</button></div>
    <canvas ref={ref} role="img" aria-label={title + ". " + caption} width={2*w} height={2*h} />
    <figcaption>{caption}</figcaption>
  </figure>;
}
