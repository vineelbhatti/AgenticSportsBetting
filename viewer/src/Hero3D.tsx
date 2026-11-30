// 3D matchup hero: both teams' real logos (SVG from /api/logo) extruded into solid badges,
// lit in team colors, floating over a drifting particle field. The logos follow a horizontal
// drag (swipe between games) and slide + spin in from the swipe direction when the game
// changes; the camera follows the mouse a little (parallax).
import { useEffect, useRef } from "react";
import * as THREE from "three";
import { SVGLoader } from "three/examples/jsm/loaders/SVGLoader.js";
import type { TeamInfo } from "./types";

const logoCache = new Map<string, Promise<THREE.Group>>();

function buildLogo(abbr: string): Promise<THREE.Group> {
  if (!logoCache.has(abbr)) {
    logoCache.set(abbr, fetch(`/api/logo/${abbr}`).then((r) => {
      if (!r.ok) throw new Error(`logo ${abbr}: ${r.status}`);
      return r.text();
    }).then((svg) => {
      const data = new SVGLoader().parse(svg);
      const group = new THREE.Group();
      data.paths.forEach((path, i) => {
        const fill = path.userData?.style?.fill;
        if (!fill || fill === "none") return;
        const color = new THREE.Color().setStyle(fill);
        const mat = new THREE.MeshStandardMaterial({ color, metalness: 0.35, roughness: 0.35, side: THREE.DoubleSide });
        for (const shape of SVGLoader.createShapes(path)) {
          const geo = new THREE.ExtrudeGeometry(shape, { depth: 14, bevelEnabled: true, bevelThickness: 2, bevelSize: 1.2, bevelSegments: 2 });
          const mesh = new THREE.Mesh(geo, mat);
          mesh.position.z = i * 0.05; // later paths sit on top of earlier ones
          group.add(mesh);
        }
      });
      // Center, flip (SVG y points down), scale to ~2 units across.
      const box = new THREE.Box3().setFromObject(group);
      const size = box.getSize(new THREE.Vector3());
      const center = box.getCenter(new THREE.Vector3());
      group.children.forEach((m) => m.position.sub(center));
      const s = 2.1 / Math.max(size.x, size.y);
      const outer = new THREE.Group();
      group.scale.set(s, -s, s);
      outer.add(group);
      return outer;
    }));
  }
  return logoCache.get(abbr)!;
}

function disposeTree(o: THREE.Object3D) {
  o.traverse((c) => {
    const m = c as THREE.Mesh;
    m.geometry?.dispose?.();
  });
}

interface Props {
  home: TeamInfo | undefined;
  away: TeamInfo | undefined;
  homeWin?: number | null; // 0..1, the favorite's logo is drawn a little larger
  drag?: number; // current swipe offset as a fraction of the hero width (-1..1)
  enterFrom?: number; // +1: new game slides in from the right (swiped to next), -1: from the left
}

export function Hero3D({ home, away, homeWin, drag = 0, enterFrom = 1 }: Props) {
  const mount = useRef<HTMLDivElement>(null);
  const state = useRef<{
    scene: THREE.Scene; slots: THREE.Group[]; lights: THREE.PointLight[]; intro: number[]; win: number;
    drag: number; dragShown: number; enter: number[];
  } | null>(null);
  const enterRef = useRef(enterFrom);
  enterRef.current = enterFrom;

  // One-time scene setup.
  useEffect(() => {
    const el = mount.current!;
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    el.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 100);
    camera.position.set(0, 0, 7.2);

    scene.add(new THREE.AmbientLight(0xffffff, 0.55));
    const key = new THREE.DirectionalLight(0xffffff, 2.2);
    key.position.set(2, 3, 6);
    scene.add(key);
    const lights = [new THREE.PointLight(0xffffff, 40, 12), new THREE.PointLight(0xffffff, 40, 12)];
    lights[0].position.set(-3.2, 1.2, 2.5);
    lights[1].position.set(3.2, 1.2, 2.5);
    lights.forEach((l) => scene.add(l));

    // Two logo slots: away on the left, home on the right.
    const slots = [new THREE.Group(), new THREE.Group()];
    slots[0].position.x = -1.9;
    slots[1].position.x = 1.9;
    slots.forEach((s) => scene.add(s));

    // Particle field.
    const N = 900;
    const pos = new Float32Array(N * 3);
    for (let i = 0; i < N; i++) {
      pos[i * 3] = (Math.random() - 0.5) * 22;
      pos[i * 3 + 1] = (Math.random() - 0.5) * 9;
      pos[i * 3 + 2] = -Math.random() * 12 - 1;
    }
    const pgeo = new THREE.BufferGeometry();
    pgeo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    const pmat = new THREE.PointsMaterial({ size: 0.035, color: 0x8fb4ff, transparent: true, opacity: 0.7, depthWrite: false });
    const particles = new THREE.Points(pgeo, pmat);
    scene.add(particles);

    // Glowing floor ring under each logo.
    const ringGeo = new THREE.RingGeometry(0.9, 1.25, 64);
    const rings = slots.map((s) => {
      const r = new THREE.Mesh(ringGeo, new THREE.MeshBasicMaterial({ color: 0x4f7cff, transparent: true, opacity: 0.25, side: THREE.DoubleSide }));
      r.rotation.x = -Math.PI / 2;
      r.position.set(s.position.x, -1.2, 0);
      scene.add(r);
      return r;
    });

    state.current = { scene, slots, lights, intro: [0, 0], win: 0.5, drag: 0, dragShown: 0, enter: [0, 0] };
    const baseX = [-1.9, 1.9];

    const mouse = { x: 0, y: 0 };
    const onMove = (e: PointerEvent) => {
      const r = el.getBoundingClientRect();
      mouse.x = ((e.clientX - r.left) / r.width - 0.5) * 2;
      mouse.y = ((e.clientY - r.top) / r.height - 0.5) * 2;
    };
    window.addEventListener("pointermove", onMove);

    const resize = () => {
      const w = el.clientWidth, h = el.clientHeight;
      renderer.setSize(w, h);
      camera.aspect = w / h;
      camera.position.z = w / h < 1.6 ? 9.5 : 7.2;
      camera.updateProjectionMatrix();
    };
    const ro = new ResizeObserver(resize);
    ro.observe(el);
    resize();

    const clock = new THREE.Clock();
    let raf = 0;
    const ease = (t: number) => 1 - Math.pow(1 - t, 4);
    const tick = () => {
      const dt = Math.min(clock.getDelta(), 0.05);
      const t = clock.elapsedTime;
      const st = state.current!;
      st.dragShown += (st.drag - st.dragShown) * 0.25; // springy follow of the finger
      slots.forEach((s, i) => {
        st.intro[i] = Math.min(1, st.intro[i] + dt / 1.1);
        const k = ease(st.intro[i]);
        const x = baseX[i] + st.dragShown * 7 + (1 - k) * st.enter[i] * 7;
        s.position.x = x;
        rings[i].position.x = x;
        s.rotation.y = (1 - k) * Math.PI * 1.5 * st.enter[i] + Math.sin(t * 0.7 + i * 1.7) * 0.28 + mouse.x * 0.25 - st.dragShown * 1.2;
        s.rotation.x = Math.sin(t * 0.5 + i) * 0.06 + mouse.y * 0.12;
        s.position.y = 0.1 + Math.sin(t * 1.1 + i * 2) * 0.09 + (1 - k) * -0.6;
        const favored = i === 1 ? st.win : 1 - st.win;
        s.scale.setScalar((0.35 + 0.65 * k) * (0.92 + 0.18 * favored) * (1 - Math.min(Math.abs(st.dragShown), 0.6) * 0.5));
        rings[i].scale.setScalar(1 + Math.sin(t * 2 + i) * 0.04);
        (rings[i].material as THREE.MeshBasicMaterial).opacity = 0.12 + 0.3 * favored;
      });
      particles.rotation.y = t * 0.012;
      particles.position.x = Math.sin(t * 0.1) * 0.4;
      camera.position.x += (mouse.x * 0.35 - camera.position.x) * 0.04;
      camera.position.y += (-mouse.y * 0.2 - camera.position.y) * 0.04;
      camera.lookAt(0, 0, 0);
      renderer.render(scene, camera);
      raf = requestAnimationFrame(tick);
    };
    tick();

    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      window.removeEventListener("pointermove", onMove);
      slots.forEach((s) => s.clear());
      pgeo.dispose();
      ringGeo.dispose();
      renderer.dispose();
      el.removeChild(renderer.domElement);
      state.current = null;
    };
  }, []);

  // Swap logos (with spin-in) when a team changes.
  useEffect(() => {
    let cancelled = false;
    [away, home].forEach((team, i) => {
      const st = state.current;
      if (!st || !team) return;
      st.lights[i].color.set(team.color);
      buildLogo(team.abbr).then((g) => {
        if (cancelled || !state.current) return;
        const slot = state.current.slots[i];
        slot.clear();
        slot.add(g.clone());
        state.current.intro[i] = 0;
        state.current.enter[i] = enterRef.current;
        state.current.drag = 0;
        state.current.dragShown = 0;
      }).catch(() => { /* logo unavailable: leave slot empty */ });
    });
    return () => { cancelled = true; };
  }, [home?.abbr, away?.abbr, home?.color, away?.color]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (state.current) state.current.win = homeWin ?? 0.5;
  }, [homeWin]);

  useEffect(() => {
    if (state.current) state.current.drag = drag;
  }, [drag]);

  useEffect(() => () => { logoCache.forEach((p) => p.then(disposeTree).catch(() => {})); }, []);

  return <div ref={mount} className="hero-canvas" aria-label={`${away?.name ?? ""} at ${home?.name ?? ""}`} role="img" />;
}
