"use client";

import { useEffect, useRef, useState } from "react";
import { useTheme } from "./ThemeProvider";

interface TrailPoint {
  x: number;
  y: number;
  age: number;
}

interface Spark {
  x: number;
  y: number;
  vx: number;
  vy: number;
  size: number;
  age: number;
  maxAge: number;
  primary: boolean;
}

function hexToRgba(hex: string, alpha: number): string {
  const clean = hex.replace("#", "");
  const full = clean.length === 3 ? clean.split("").map((c) => c + c).join("") : clean;
  const num = parseInt(full, 16);
  return `rgba(${(num >> 16) & 255}, ${(num >> 8) & 255}, ${num & 255}, ${alpha})`;
}

/**
 * Original lightweight Canvas2D theme-aware continuous glowing cursor line trail.
 * NOTE: Official React Bits Pro Arc Cursor requires REACTBITS_LICENSE_KEY, which is
 * not present in this environment. We do NOT bypass the licensed registry and do
 * NOT claim this original fallback is the official Arc Cursor.
 */
export function ArcCursorLayer() {
  const { theme, reducedMotion } = useTheme();
  const [enabled, setEnabled] = useState(false);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const colorsRef = useRef({
    primary: theme.vars.cursorPrimary,
    secondary: theme.vars.cursorSecondary,
  });

  useEffect(() => {
    colorsRef.current = {
      primary: theme.vars.cursorPrimary,
      secondary: theme.vars.cursorSecondary,
    };
  }, [theme.vars.cursorPrimary, theme.vars.cursorSecondary]);

  useEffect(() => {
    const isFine = window.matchMedia("(pointer: fine)").matches;
    setEnabled(isFine && !reducedMotion);
  }, [reducedMotion]);

  useEffect(() => {
    if (!enabled) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let w = window.innerWidth;
    let h = window.innerHeight;
    const resize = () => {
      w = window.innerWidth;
      h = window.innerHeight;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resize();

    const trail: TrailPoint[] = [];
    const sparks: Spark[] = [];
    let lastX = -100;
    let lastY = -100;
    let curX = -100;
    let curY = -100;
    let inside = false;
    let headAlpha = 0;

    const onMove = (e: PointerEvent) => {
      if (!inside) {
        curX = e.clientX;
        curY = e.clientY;
        lastX = e.clientX;
        lastY = e.clientY;
      }
      inside = true;
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      const dist = Math.hypot(dx, dy);
      lastX = e.clientX;
      lastY = e.clientY;

      if (dist > 4 && sparks.length < 30) {
        sparks.push({
          x: e.clientX + (Math.random() - 0.5) * 8,
          y: e.clientY + (Math.random() - 0.5) * 8,
          vx: -dx * 0.06 + (Math.random() - 0.5) * 0.65,
          vy: -dy * 0.06 + (Math.random() - 0.5) * 0.65,
          size: 1.8 + Math.random() * 2.4,
          age: 0,
          maxAge: 26 + Math.random() * 18,
          primary: Math.random() > 0.35,
        });
      }
    };

    const onLeave = () => {
      inside = false;
    };

    window.addEventListener("pointermove", onMove, { passive: true });
    document.documentElement.addEventListener("pointerleave", onLeave);
    window.addEventListener("resize", resize);

    let rafId = 0;
    const MAX_AGE = 26;

    const tick = () => {
      rafId = requestAnimationFrame(tick);
      if (document.hidden) return;
      ctx.clearRect(0, 0, w, h);

      headAlpha += ((inside ? 1 : 0) - headAlpha) * 0.14;
      if (inside) {
        curX += (lastX - curX) * 0.36;
        curY += (lastY - curY) * 0.36;
        const head = trail[trail.length - 1];
        if (!head || Math.hypot(curX - head.x, curY - head.y) > 1.2) {
          trail.push({ x: curX, y: curY, age: 0 });
          if (trail.length > 36) trail.shift();
        }
      }

      for (let i = trail.length - 1; i >= 0; i--) {
        trail[i].age += 1;
        if (trail[i].age >= MAX_AGE) trail.splice(i, 1);
      }

      const { primary, secondary } = colorsRef.current;

      // Tapered smooth glowing quadratic trail
      if (trail.length > 2) {
        ctx.save();
        ctx.lineCap = "round";
        ctx.lineJoin = "round";

        for (let i = 1; i < trail.length - 1; i++) {
          const p0 = trail[i - 1];
          const p1 = trail[i];
          const p2 = trail[i + 1];
          const mx1 = (p0.x + p1.x) * 0.5;
          const my1 = (p0.y + p1.y) * 0.5;
          const mx2 = (p1.x + p2.x) * 0.5;
          const my2 = (p1.y + p2.y) * 0.5;
          const life = Math.max(0, 1 - p1.age / MAX_AGE);
          const t = i / trail.length;
          const alpha = life * t * 0.68;

          // Subtle outer glow stroke
          ctx.beginPath();
          ctx.moveTo(mx1, my1);
          ctx.quadraticCurveTo(p1.x, p1.y, mx2, my2);
          ctx.strokeStyle = hexToRgba(t > 0.45 ? primary : secondary, alpha * 0.32);
          ctx.lineWidth = 4.6 * life * (0.4 + t * 0.6);
          ctx.stroke();

          // Thin luminous inner line
          ctx.beginPath();
          ctx.moveTo(mx1, my1);
          ctx.quadraticCurveTo(p1.x, p1.y, mx2, my2);
          ctx.strokeStyle = hexToRgba(t > 0.55 ? primary : secondary, alpha);
          ctx.lineWidth = 1.45 * life * (0.45 + t * 0.55);
          ctx.stroke();
        }
        ctx.restore();
      }

      // Subtle diamond micro-particles drifting along path
      for (let i = sparks.length - 1; i >= 0; i--) {
        const s = sparks[i];
        s.age++;
        if (s.age >= s.maxAge) {
          sparks.splice(i, 1);
          continue;
        }
        s.x += s.vx;
        s.y += s.vy;
        const p = 1 - s.age / s.maxAge;
        ctx.save();
        ctx.translate(s.x, s.y);
        ctx.rotate(Math.PI / 4 + s.age * 0.05);
        const r = s.size * p;
        ctx.fillStyle = hexToRgba(s.primary ? primary : secondary, p * 0.58);
        ctx.fillRect(-r / 2, -r / 2, r, r);
        ctx.restore();
      }

      // Gentle cursor anchor dot glow (keeps native pointer visible)
      if (headAlpha > 0.02 && inside) {
        const g = ctx.createRadialGradient(curX, curY, 0, curX, curY, 22);
        g.addColorStop(0, hexToRgba(primary, 0.28 * headAlpha));
        g.addColorStop(1, "rgba(0,0,0,0)");
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.arc(curX, curY, 22, 0, Math.PI * 2);
        ctx.fill();
      }
    };

    tick();

    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener("pointermove", onMove);
      document.documentElement.removeEventListener("pointerleave", onLeave);
      window.removeEventListener("resize", resize);
    };
  }, [enabled]);

  if (!enabled) return null;

  return (
    <canvas
      ref={canvasRef}
      data-cursor-engine="canvas2d-line-fallback"
      className="pointer-events-none fixed inset-0 z-10 h-full w-full"
      aria-hidden="true"
    />
  );
}
