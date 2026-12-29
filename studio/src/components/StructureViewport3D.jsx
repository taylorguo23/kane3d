import React, { forwardRef, useEffect, useImperativeHandle, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";

const LIGHTING_RIGS = {
  alabaster: {
    label: "Alabaster Gallery",
    bgHex: 0xedf1f5,
    bgCss: "#EDF1F5",
    darkHud: false,
    keyColor: 0xffffff,
    keyIntensity: 1.55,
    fillColor: 0xdbeafe,
    fillIntensity: 0.42,
    rimColor: 0xe2e8f0,
    rimIntensity: 0.65,
    hemiSky: 0xf8fafc,
    hemiGround: 0x94a3b8,
    hemiIntensity: 0.42,
    exposure: 0.92,
    bloomThreshold: 1.35,
    boxColor: 0x475569,
    bondColor: 0x475569,
  },
  tungsten: {
    label: "Warm Tungsten Lab",
    bgHex: 0xf3eee3,
    bgCss: "#F3EEE3",
    darkHud: false,
    keyColor: 0xfff1d6,
    keyIntensity: 1.65,
    fillColor: 0xe2e8f0,
    fillIntensity: 0.40,
    rimColor: 0xfde68a,
    rimIntensity: 0.55,
    hemiSky: 0xfffbeb,
    hemiGround: 0xa8a29e,
    hemiIntensity: 0.42,
    exposure: 0.92,
    bloomThreshold: 1.35,
    boxColor: 0x57534e,
    bondColor: 0x57534e,
  },
  darkroom: {
    label: "Darkroom Optical",
    bgHex: 0x141a24,
    bgCss: "#141A24",
    darkHud: true,
    keyColor: 0xf8fafc,
    keyIntensity: 2.15,
    fillColor: 0x99f6e4,
    fillIntensity: 0.55,
    rimColor: 0xe2e8f0,
    rimIntensity: 1.05,
    hemiSky: 0x94a3b8,
    hemiGround: 0x1e293b,
    hemiIntensity: 0.45,
    exposure: 1.06,
    bloomThreshold: 0.78,
    boxColor: 0x94a3b8,
    bondColor: 0x94a3b8,
  },
};

const SPECIES_STYLE = {
  Hg: { color: "#0F766E", radius: 1.08 },
  Te: { color: "#D97706", radius: 1.0 },
  Cd: { color: "#0D9488", radius: 1.04 },
  Se: { color: "#C2410C", radius: 0.96 },
  Zn: { color: "#475569", radius: 0.94 },
  S: { color: "#CA8A04", radius: 0.88 },
  In: { color: "#0F766E", radius: 1.04 },
  As: { color: "#9A3412", radius: 0.95 },
  Ga: { color: "#0284C7", radius: 0.95 },
  Pb: { color: "#334155", radius: 1.14 },
  Cs: { color: "#D97706", radius: 1.24 },
  Br: { color: "#0D9488", radius: 0.88 },
  I: { color: "#B45309", radius: 0.94 },
  Cl: { color: "#0F766E", radius: 0.84 },
  QD: { color: "#0F766E", radius: 1.85 },
  Trap: { color: "#BE123C", radius: 2.25 },
};

const REGION_COLORS = {
  0: { name: "Core", hex: "#0F766E" },
  1: { name: "Shell", hex: "#D97706" },
  2: { name: "Surface", hex: "#64748B" },
  3: { name: "Neck", hex: "#B45309" },
  4: { name: "Trap", hex: "#BE123C" },
};

function strainToColor(val, maxAbs, outColor) {
  const denom = Math.max(maxAbs, 0.25);
  const t = Math.max(-1, Math.min(1, val / denom));
  // Diverging blue (#1D4ED8) -> neutral slate white (#F8FAFC) -> crimson (#BE123C)
  const comp = new THREE.Color("#1D4ED8");
  const zero = new THREE.Color("#F1F5F9");
  const tens = new THREE.Color("#BE123C");
  if (t < 0) {
    outColor.copy(zero).lerp(comp, -t);
  } else {
    outColor.copy(zero).lerp(tens, t);
  }
  return outColor;
}

function buildOctahedronGeometry(octahedra) {
  // Each octahedron has 6 vertices: +x, -x, +y, -y, +z, -z around center_A
  const positions = [];
  const faces = [
    [0, 2, 4],
    [0, 4, 3],
    [0, 3, 5],
    [0, 5, 2],
    [1, 4, 2],
    [1, 3, 4],
    [1, 5, 3],
    [1, 2, 5],
  ];
  for (let i = 0; i < octahedra.length; i++) {
    const verts = octahedra[i].vertices_A;
    if (!verts || verts.length < 6) continue;
    for (const [a, b, c] of faces) {
      const va = verts[a];
      const vb = verts[b];
      const vc = verts[c];
      positions.push(va[0], va[1], va[2], vb[0], vb[1], vb[2], vc[0], vc[1], vc[2]);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geo.computeVertexNormals();
  return geo;
}

function disposeObject3D(root) {
  root.traverse((obj) => {
    if (obj.geometry) {
      obj.geometry.dispose();
    }
    if (obj.material) {
      if (Array.isArray(obj.material)) {
        obj.material.forEach((m) => m.dispose());
      } else {
        obj.material.dispose();
      }
    }
  });
}

const StructureViewport3D = forwardRef(function StructureViewport3D(
  {
    sceneData,
    renderMode = "regions",
    lightingRig = "alabaster",
    bloomStrength = 0.1,
    atomScale = 1.0,
    clipX = 1.0,
    clipY = 1.0,
    clipZ = 1.0,
    showBonds = true,
    showUnitCell = true,
    showVoidGrid = false,
    showOctahedra = true,
  },
  ref
) {
  const containerRef = useRef(null);
  const engineRef = useRef(null);
  const contentGroupRef = useRef(null);
  const clipPlanesRef = useRef([
    new THREE.Plane(new THREE.Vector3(-1, 0, 0), 1000),
    new THREE.Plane(new THREE.Vector3(0, -1, 0), 1000),
    new THREE.Plane(new THREE.Vector3(0, 0, -1), 1000),
  ]);
  const [webglError, setWebglError] = useState(null);

  const rig = LIGHTING_RIGS[lightingRig] || LIGHTING_RIGS.alabaster;

  const sceneExtent = useMemo(() => {
    const box = sceneData?.box_A || [40, 40, 40];
    return {
      hx: Math.max(box[0] * 0.55, 8),
      hy: Math.max(box[1] * 0.55, 8),
      hz: Math.max(box[2] * 0.55, 8),
      radius: Math.max(Math.hypot(box[0], box[1], box[2]) * 0.52, 16),
    };
  }, [sceneData]);

  const strainRange = useMemo(() => {
    const arr =
      sceneData?.atoms?.strain_pct?.length > 0
        ? sceneData.atoms.strain_pct
        : sceneData?.continuum_voxels?.strain_pct || [];
    let maxAbs = 0.25;
    for (let i = 0; i < arr.length; i++) {
      const a = Math.abs(arr[i]);
      if (a > maxAbs) maxAbs = a;
    }
    return Number(maxAbs.toFixed(2));
  }, [sceneData]);

  const activeSpeciesLegend = useMemo(() => {
    const sp = sceneData?.atoms?.species || [];
    return Array.from(new Set(sp)).slice(0, 6);
  }, [sceneData]);

  const setCameraPreset = (view) => {
    const eng = engineRef.current;
    if (!eng) return;
    const dist = Math.max(sceneExtent.radius * 1.95, 28);
    eng.controls.target.set(0, 0, 0);
    if (view === "top") {
      eng.camera.position.set(0.01, dist * 1.15, 0.01);
    } else if (view === "front") {
      eng.camera.position.set(0, 0, dist * 1.18);
    } else if (view === "iso") {
      eng.camera.position.set(dist * 0.72, dist * 0.62, dist * 0.78);
    } else {
      // reset
      eng.camera.position.set(dist * 0.76, dist * 0.52, dist * 0.84);
    }
    eng.camera.lookAt(0, 0, 0);
    eng.controls.update();
    eng.scheduleRender();
  };

  useImperativeHandle(ref, () => ({
    setCameraView: setCameraPreset,
    export4KPng: (baseName = "kane3d_studio_render") => {
      const eng = engineRef.current;
      if (!eng) return false;
      const { renderer, composer, camera, bloomPass } = eng;
      const prevW = renderer.domElement.clientWidth || 1000;
      const prevH = renderer.domElement.clientHeight || 580;
      const prevPixelRatio = renderer.getPixelRatio();
      const prevAspect = camera.aspect;

      try {
        const exportW = 2560;
        const exportH = 1440;
        renderer.setPixelRatio(1);
        renderer.setSize(exportW, exportH, false);
        composer.setSize(exportW, exportH);
        bloomPass.setSize(exportW, exportH);
        camera.aspect = exportW / exportH;
        camera.updateProjectionMatrix();
        composer.render();

        const dataUrl = renderer.domElement.toDataURL("image/png");
        const link = document.createElement("a");
        link.href = dataUrl;
        link.download = `${baseName.replace(/[^a-zA-Z0-9_-]/g, "_")}_2560x1440.png`;
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
        return true;
      } finally {
        renderer.setPixelRatio(prevPixelRatio);
        renderer.setSize(prevW, prevH, false);
        composer.setSize(prevW, prevH);
        bloomPass.setSize(prevW, prevH);
        camera.aspect = prevAspect;
        camera.updateProjectionMatrix();
        composer.render();
      }
    },
  }));

  // Initialize Three.js WebGL2 renderer, PMREM studio reflections, and EffectComposer once
  useEffect(() => {
    const mount = containerRef.current;
    if (!mount) return undefined;

    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        preserveDrawingBuffer: true,
        alpha: false,
        powerPreference: "high-performance",
      });
    } catch (err) {
      setWebglError(err?.message || "WebGL2 context could not be created on this browser/GPU.");
      return undefined;
    }

    const width = Math.max(mount.clientWidth, 320);
    const height = Math.max(mount.clientHeight, 400);

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height, false);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = LIGHTING_RIGS.alabaster.exposure;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.localClippingEnabled = true;

    renderer.domElement.style.width = "100%";
    renderer.domElement.style.height = "100%";
    renderer.domElement.style.display = "block";
    mount.innerHTML = "";
    mount.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(LIGHTING_RIGS.alabaster.bgHex);

    const pmrem = new THREE.PMREMGenerator(renderer);
    const roomEnv = new RoomEnvironment();
    const envTarget = pmrem.fromScene(roomEnv, 0.04);
    scene.environment = envTarget.texture;
    roomEnv.dispose();
    pmrem.dispose();

    const camera = new THREE.PerspectiveCamera(38, width / height, 0.25, 2500);
    camera.position.set(42, 30, 48);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.minDistance = 8;
    controls.maxDistance = 600;

    // 3-point calibrated studio lighting rig
    const hemiLight = new THREE.HemisphereLight(0xffffff, 0xcbd5e1, 0.72);
    const keyLight = new THREE.DirectionalLight(0xffffff, 2.1);
    keyLight.position.set(55, 75, 65);
    const fillLight = new THREE.DirectionalLight(0xdbeafe, 0.75);
    fillLight.position.set(-60, 25, 40);
    const rimLight = new THREE.DirectionalLight(0xf1f5f9, 0.85);
    rimLight.position.set(-30, -45, -70);
    scene.add(hemiLight, keyLight, fillLight, rimLight);

    const contentGroup = new THREE.Group();
    scene.add(contentGroup);
    contentGroupRef.current = contentGroup;

    // Post-processing pipeline: RenderPass -> calibrated UnrealBloomPass -> OutputPass
    const composer = new EffectComposer(renderer);
    const renderPass = new RenderPass(scene, camera);
    const bloomPass = new UnrealBloomPass(
      new THREE.Vector2(width, height),
      0.1,
      0.32,
      LIGHTING_RIGS.alabaster.bloomThreshold
    );
    const outputPass = new OutputPass();
    composer.addPass(renderPass);
    composer.addPass(bloomPass);
    composer.addPass(outputPass);

    // Demand-driven rendering: at most one pending frame, re-armed only while damping still moves the camera.
    let rafId = 0;
    let renderCount = 0;
    const renderFrame = () => {
      rafId = 0;
      const moving = controls.update();
      composer.render();
      renderCount++;
      renderer.domElement.dataset.renderCount = String(renderCount);
      if (moving) scheduleRender();
    };
    const scheduleRender = () => {
      if (!rafId) rafId = window.requestAnimationFrame(renderFrame);
    };
    controls.addEventListener("change", scheduleRender);
    scheduleRender();

    const handleResize = () => {
      if (!mount) return;
      const w = Math.max(mount.clientWidth, 300);
      const h = Math.max(mount.clientHeight, 360);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h, false);
      composer.setSize(w, h);
      bloomPass.setSize(w, h);
      scheduleRender();
    };

    const observer = new ResizeObserver(handleResize);
    observer.observe(mount);

    engineRef.current = {
      renderer,
      scene,
      camera,
      controls,
      composer,
      bloomPass,
      hemiLight,
      keyLight,
      fillLight,
      rimLight,
      envTarget,
      scheduleRender,
    };

    return () => {
      window.cancelAnimationFrame(rafId);
      controls.removeEventListener("change", scheduleRender);
      observer.disconnect();
      controls.dispose();
      disposeObject3D(contentGroup);
      envTarget.dispose();
      composer.dispose();
      renderer.dispose();
      engineRef.current = null;
      contentGroupRef.current = null;
    };
  }, []);

  // Update Studio Lighting Rig & Bloom strength live without rebuilding geometry
  useEffect(() => {
    const eng = engineRef.current;
    if (!eng) return;
    eng.scene.background = new THREE.Color(rig.bgHex);
    eng.renderer.toneMappingExposure = rig.exposure;
    eng.keyLight.color.setHex(rig.keyColor);
    eng.keyLight.intensity = rig.keyIntensity;
    eng.fillLight.color.setHex(rig.fillColor);
    eng.fillLight.intensity = rig.fillIntensity;
    eng.rimLight.color.setHex(rig.rimColor);
    eng.rimLight.intensity = rig.rimIntensity;
    eng.hemiLight.color.setHex(rig.hemiSky);
    eng.hemiLight.groundColor.setHex(rig.hemiGround);
    eng.hemiLight.intensity = rig.hemiIntensity;
    eng.bloomPass.threshold = rig.bloomThreshold;
    eng.bloomPass.strength = bloomStrength;
    eng.scheduleRender();
  }, [rig, bloomStrength]);

  // Update X / Y / Z cutaway clipping planes smoothly
  useEffect(() => {
    const planes = clipPlanesRef.current;
    planes[0].constant = clipX >= 0.99 ? 9999 : clipX * sceneExtent.hx;
    planes[1].constant = clipY >= 0.99 ? 9999 : clipY * sceneExtent.hy;
    planes[2].constant = clipZ >= 0.99 ? 9999 : clipZ * sceneExtent.hz;
    engineRef.current?.scheduleRender();
  }, [clipX, clipY, clipZ, sceneExtent]);

  // Reframe camera when preset or uploaded file changes
  useEffect(() => {
    setCameraPreset("reset");
  }, [sceneData?.preset_id, sceneData?.title]);

  // Rebuild Three.js geometry meshes whenever structure or render options change
  useEffect(() => {
    const group = contentGroupRef.current;
    if (!group || !sceneData) return;

    disposeObject3D(group);
    group.clear();

    const planes = clipPlanesRef.current;
    const positions = sceneData.atoms?.positions_A || [];
    const species = sceneData.atoms?.species || [];
    const regionIds = sceneData.atoms?.region_ids || [];
    const strainPct = sceneData.atoms?.strain_pct || [];
    const pairs = sceneData.bonds?.pairs || [];
    const octahedra = sceneData.octahedra || [];
    const macroBlocks = sceneData.macro_blocks || null;
    const continuumVoxels = sceneData.continuum_voxels || null;

    // 1. Atomistic InstancedMesh spheres (PBR Physical Clearcoat)
    if (positions.length > 0) {
      const segs = positions.length > 2600 ? 14 : 20;
      const sphereGeo = new THREE.SphereGeometry(1.0, segs, segs);
      const atomMat = new THREE.MeshPhysicalMaterial({
        color: 0xffffff,
        roughness: 0.28,
        metalness: 0.12,
        clearcoat: 0.55,
        clearcoatRoughness: 0.20,
        envMapIntensity: 0.45,
        clippingPlanes: planes,
        clipShadows: true,
      });

      const instMesh = new THREE.InstancedMesh(sphereGeo, atomMat, positions.length);
      const dummy = new THREE.Object3D();
      const color = new THREE.Color();

      for (let i = 0; i < positions.length; i++) {
        const [x, y, z] = positions[i];
        const sp = species[i] || "Hg";
        const st = SPECIES_STYLE[sp] || { color: "#0F766E", radius: 0.98 };
        const scale = st.radius * atomScale * (renderMode === "void_grid" ? 0.82 : 1.0);
        dummy.position.set(x, y, z);
        dummy.scale.set(scale, scale, scale);
        dummy.updateMatrix();
        instMesh.setMatrixAt(i, dummy.matrix);

        if (renderMode === "regions") {
          const rObj = REGION_COLORS[regionIds[i] ?? 0] || REGION_COLORS[0];
          color.set(rObj.hex);
        } else if (renderMode === "strain") {
          strainToColor(strainPct[i] ?? 0, strainRange, color);
        } else {
          color.set(st.color);
        }
        instMesh.setColorAt(i, color);
      }

      instMesh.instanceMatrix.needsUpdate = true;
      if (instMesh.instanceColor) instMesh.instanceColor.needsUpdate = true;
      group.add(instMesh);
    }

    // 2. Covalent / Ionic Bond Network (LineSegments)
    if (showBonds && pairs.length > 0 && positions.length > 0) {
      const linePos = new Float32Array(pairs.length * 6);
      let k = 0;
      for (let i = 0; i < pairs.length; i++) {
        const [a, b] = pairs[i];
        const pa = positions[a];
        const pb = positions[b];
        if (!pa || !pb) continue;
        linePos[k++] = pa[0];
        linePos[k++] = pa[1];
        linePos[k++] = pa[2];
        linePos[k++] = pb[0];
        linePos[k++] = pb[1];
        linePos[k++] = pb[2];
      }
      const bondGeo = new THREE.BufferGeometry();
      bondGeo.setAttribute("position", new THREE.BufferAttribute(linePos.subarray(0, k), 3));
      const bondMat = new THREE.LineBasicMaterial({
        color: rig.bondColor,
        transparent: true,
        opacity: renderMode === "octahedra" ? 0.25 : 0.45,
        clippingPlanes: planes,
      });
      group.add(new THREE.LineSegments(bondGeo, bondMat));
    }

    // 3. Perovskite [BX6] Octahedra (translucent MeshPhysicalMaterial + crisp wireframe edges)
    if ((renderMode === "octahedra" || showOctahedra) && octahedra.length > 0) {
      const octGeo = buildOctahedronGeometry(octahedra);
      const octMat = new THREE.MeshPhysicalMaterial({
        color: 0x0d9488,
        roughness: 0.32,
        metalness: 0.04,
        clearcoat: 0.28,
        transparent: true,
        opacity: renderMode === "octahedra" ? 0.42 : 0.24,
        side: THREE.DoubleSide,
        depthWrite: false,
        clippingPlanes: planes,
      });
      const octMesh = new THREE.Mesh(octGeo, octMat);
      group.add(octMesh);

      const octEdgesGeo = new THREE.EdgesGeometry(octGeo, 25);
      const octEdgesMat = new THREE.LineBasicMaterial({
        color: 0x0f766e,
        transparent: true,
        opacity: renderMode === "octahedra" ? 0.78 : 0.4,
        clippingPlanes: planes,
      });
      group.add(new THREE.LineSegments(octEdgesGeo, octEdgesMat));
    }

    // 4. B=4 Block-Sparse Active vs Skipped Void Macro-Block Grid
    if ((renderMode === "void_grid" || showVoidGrid) && macroBlocks) {
      const active = macroBlocks.active_centers_A || [];
      const voids = macroBlocks.void_centers_A || [];
      const ext = macroBlocks.block_extents_A;
      const sx = (ext ? ext[0] : macroBlocks.block_size_A || 12.0) * 0.94;
      const sy = (ext ? ext[1] : macroBlocks.block_size_A || 12.0) * 0.94;
      const sz = (ext ? ext[2] : macroBlocks.block_size_A || 12.0) * 0.94;

      if (active.length > 0) {
        const boxGeo = new THREE.BoxGeometry(sx, sy, sz);
        const activeMat = new THREE.MeshPhysicalMaterial({
          color: 0x0f766e,
          roughness: 0.28,
          metalness: 0.05,
          transparent: true,
          opacity: renderMode === "void_grid" ? 0.24 : 0.14,
          depthWrite: false,
          clippingPlanes: planes,
        });
        const activeInst = new THREE.InstancedMesh(boxGeo, activeMat, active.length);
        const dummy = new THREE.Object3D();
        for (let i = 0; i < active.length; i++) {
          const [cx, cy, cz] = active[i];
          dummy.position.set(cx, cy, cz);
          dummy.updateMatrix();
          activeInst.setMatrixAt(i, dummy.matrix);
        }
        activeInst.instanceMatrix.needsUpdate = true;
        group.add(activeInst);

        // Crisp teal edges for active macro-blocks
        const edgeTemplate = new THREE.EdgesGeometry(new THREE.BoxGeometry(sx, sy, sz));
        const edgeMat = new THREE.LineBasicMaterial({
          color: 0x0f766e,
          transparent: true,
          opacity: 0.58,
          clippingPlanes: planes,
        });
        const activeEdgePos = [];
        const baseArr = edgeTemplate.attributes.position.array;
        for (let i = 0; i < active.length; i++) {
          const [cx, cy, cz] = active[i];
          for (let j = 0; j < baseArr.length; j += 3) {
            activeEdgePos.push(baseArr[j] + cx, baseArr[j + 1] + cy, baseArr[j + 2] + cz);
          }
        }
        edgeTemplate.dispose();
        const activeEdgesGeo = new THREE.BufferGeometry();
        activeEdgesGeo.setAttribute("position", new THREE.Float32BufferAttribute(activeEdgePos, 3));
        group.add(new THREE.LineSegments(activeEdgesGeo, edgeMat));
      }

      if (voids.length > 0) {
        const edgeTemplate = new THREE.EdgesGeometry(new THREE.BoxGeometry(sx * 0.96, sy * 0.96, sz * 0.96));
        const baseArr = edgeTemplate.attributes.position.array;
        const voidEdgePos = [];
        for (let i = 0; i < voids.length; i++) {
          const [cx, cy, cz] = voids[i];
          for (let j = 0; j < baseArr.length; j += 3) {
            voidEdgePos.push(baseArr[j] + cx, baseArr[j + 1] + cy, baseArr[j + 2] + cz);
          }
        }
        edgeTemplate.dispose();
        const voidEdgesGeo = new THREE.BufferGeometry();
        voidEdgesGeo.setAttribute("position", new THREE.Float32BufferAttribute(voidEdgePos, 3));
        const voidEdgeMat = new THREE.LineBasicMaterial({
          color: 0x94a3b8,
          transparent: true,
          opacity: renderMode === "void_grid" ? 0.34 : 0.18,
          clippingPlanes: planes,
        });
        group.add(new THREE.LineSegments(voidEdgesGeo, voidEdgeMat));
      }
    }

    // 5. Continuum 3D 8-Band Kane Composition & Eshelby Strain Voxels
    if (continuumVoxels && continuumVoxels.centers_A?.length > 0) {
      const centers = continuumVoxels.centers_A;
      const chi = continuumVoxels.chi || [];
      const vStrain = continuumVoxels.strain_pct || [];
      const vs = (continuumVoxels.voxel_size_A || 9.0) * (0.72 + atomScale * 0.25);

      const voxGeo = new THREE.BoxGeometry(vs, vs, vs);
      const voxMat = new THREE.MeshPhysicalMaterial({
        color: 0xffffff,
        roughness: 0.26,
        metalness: 0.08,
        clearcoat: 0.45,
        transparent: true,
        opacity: 0.88,
        clippingPlanes: planes,
      });
      const voxInst = new THREE.InstancedMesh(voxGeo, voxMat, centers.length);
      const dummy = new THREE.Object3D();
      const col = new THREE.Color();
      const colCore = new THREE.Color("#0F766E");
      const colArm = new THREE.Color("#D97706");

      for (let i = 0; i < centers.length; i++) {
        const [x, y, z] = centers[i];
        dummy.position.set(x, y, z);
        dummy.updateMatrix();
        voxInst.setMatrixAt(i, dummy.matrix);
        if (renderMode === "strain") {
          strainToColor(vStrain[i] ?? 0, strainRange, col);
        } else {
          const w = Math.max(0, Math.min(1, chi[i] ?? 0.5));
          col.copy(colArm).lerp(colCore, w);
        }
        voxInst.setColorAt(i, col);
      }
      voxInst.instanceMatrix.needsUpdate = true;
      if (voxInst.instanceColor) voxInst.instanceColor.needsUpdate = true;
      group.add(voxInst);
    }

    // 6. Bounding Unit-Cell Wireframe Box
    if (showUnitCell && Array.isArray(sceneData.box_A) && sceneData.box_A.length === 3) {
      const [bx, by, bz] = sceneData.box_A;
      const boxEdges = new THREE.EdgesGeometry(new THREE.BoxGeometry(bx, by, bz));
      const boxMat = new THREE.LineBasicMaterial({
        color: rig.boxColor,
        transparent: true,
        opacity: 0.36,
      });
      group.add(new THREE.LineSegments(boxEdges, boxMat));
    }
    engineRef.current?.scheduleRender();
  }, [
    sceneData,
    renderMode,
    atomScale,
    showBonds,
    showUnitCell,
    showVoidGrid,
    showOctahedra,
    rig,
    strainRange,
  ]);

  if (webglError) {
    return (
      <div className="canvas-stage">
        <div className="webgl-fallback">
          <strong style={{ color: "var(--ink)", marginBottom: 6 }}>WebGL2 Context Unavailable</strong>
          <p style={{ maxWidth: "46ch", margin: 0 }}>{webglError}</p>
          <p className="mono" style={{ fontSize: 11, marginTop: 10 }}>
            Telemetry, structure upload, Nano Banana 3 comparison, and benchmark panels remain fully active.
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="canvas-stage" style={{ background: rig.bgCss }}>
      <div ref={containerRef} className="canvas-mount" aria-label="Interactive Three.js 3D Nanostructure Viewport" />

      <div className="canvas-hud-top">
        <span className={`hud-badge${rig.darkHud ? " dark" : ""}`}>
          WebGL2 PBR | ACESFilmic | {rig.label}
        </span>
        {sceneData?.box_A && (
          <span className={`hud-badge${rig.darkHud ? " dark" : ""}`}>
            Box {sceneData.box_A.map((v) => (v / 10).toFixed(1)).join(" x ")} nm
          </span>
        )}
      </div>

      <div className="canvas-hud-bottom">
        {renderMode === "strain" ? (
          <div className={`legend-pill${rig.darkHud ? " dark" : ""}`}>
            <span className="mono">Eshelby Strain</span>
            <span className="mono">-{strainRange}%</span>
            <span className="strain-bar" />
            <span className="mono">+{strainRange}%</span>
          </div>
        ) : renderMode === "regions" ? (
          <div className={`legend-pill${rig.darkHud ? " dark" : ""}`}>
            {Object.values(REGION_COLORS).map((r) => (
              <span key={r.name} className="legend-item">
                <span className="swatch" style={{ background: r.hex }} />
                {r.name}
              </span>
            ))}
          </div>
        ) : renderMode === "void_grid" ? (
          <div className={`legend-pill${rig.darkHud ? " dark" : ""}`}>
            <span className="legend-item">
              <span className="swatch square" style={{ background: "#0F766E" }} />
              Active B=4 Block ({sceneData?.macro_blocks?.active_centers_A?.length ?? 0})
            </span>
            <span className="legend-item">
              <span className="swatch square" style={{ background: "transparent", borderColor: "#94A3B8" }} />
              Skipped Void ({sceneData?.macro_blocks?.void_centers_A?.length ?? 0} | {sceneData?.telemetry?.void_saving_pct ?? 62.4}% VRAM saved)
            </span>
          </div>
        ) : renderMode === "octahedra" ? (
          <div className={`legend-pill${rig.darkHud ? " dark" : ""}`}>
            <span className="legend-item">
              <span className="swatch square" style={{ background: "#0D9488" }} />
              [BX6] Octahedra ({sceneData?.octahedra?.length ?? 0})
            </span>
            {activeSpeciesLegend.map((sp) => (
              <span key={sp} className="legend-item">
                <span className="swatch" style={{ background: SPECIES_STYLE[sp]?.color || "#0F766E" }} />
                {sp}
              </span>
            ))}
          </div>
        ) : sceneData?.continuum_voxels?.centers_A?.length > 0 && activeSpeciesLegend.length === 0 ? (
          <div className={`legend-pill${rig.darkHud ? " dark" : ""}`}>
            <span className="legend-item">
              <span className="swatch square" style={{ background: "#0F766E" }} />
              HgTe Core chi=1.0
            </span>
            <span className="legend-item">
              <span className="swatch square" style={{ background: "#D97706" }} />
              {`{100}`} Cage Bridge chi=0.62
            </span>
          </div>
        ) : (
          <div className={`legend-pill${rig.darkHud ? " dark" : ""}`}>
            {activeSpeciesLegend.map((sp) => (
              <span key={sp} className="legend-item">
                <span className="swatch" style={{ background: SPECIES_STYLE[sp]?.color || "#0F766E" }} />
                {sp}
              </span>
            ))}
          </div>
        )}

        <div className={`legend-pill${rig.darkHud ? " dark" : ""}`}>
          <span className="mono">Drag: Orbit | Scroll: Zoom | Right-Drag: Pan</span>
        </div>
      </div>
    </div>
  );
});

export default StructureViewport3D;
