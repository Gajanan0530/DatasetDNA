// The family tree and the map, drawn with Cytoscape.js. Parents sit above children
// (dagre, top to bottom). Link kind is shown by colour AND line style (solid arrow,
// dashed, dotted), so it never rests on colour alone. Low-confidence links are thinner,
// see-through and marked "low" in the hover. The canvas is not readable by screen readers,
// so every page that uses it also shows the same data as a list or a table.

import cytoscape, { type Core, type ElementDefinition } from "cytoscape";
import dagre from "cytoscape-dagre";
import { useEffect, useRef, useState } from "react";

import { KIND_LABEL, directionSourceLabel, pct, type GraphData } from "../logic";

cytoscape.use(dagre);

interface Props {
  data: GraphData;
  label: string;
  selectedLink?: string | null;
  onSelectLink?: (id: string) => void;
  onSelectNode?: (id: string) => void;
  layout?: "tree" | "map";
  className?: string;
}

function tokens(): Record<string, string> {
  const css = getComputedStyle(document.documentElement);
  const v = (n: string) => css.getPropertyValue(n).trim();
  return {
    ink: v("--ink"),
    ink2: v("--ink-2"),
    node: v("--node"),
    ring: v("--node-ring"),
    accent: v("--accent"),
    surface: v("--surface"),
    parent: v("--kind-parent"),
    related: v("--kind-related"),
    sibling: v("--kind-sibling"),
    warn: v("--warn"),
    font: v("--font"),
  };
}

function style(t: Record<string, string>): cytoscape.StylesheetJsonBlock[] {
  return [
    {
      selector: "node",
      style: {
        label: "data(label)",
        "background-color": t.node,
        "border-width": 2,
        "border-color": t.ring,
        color: t.ink,
        "font-family": t.font,
        "font-size": 12,
        "text-valign": "bottom",
        "text-margin-y": 6,
        "text-wrap": "ellipsis",
        "text-max-width": "140px",
        "text-background-color": t.surface,
        "text-background-opacity": 0.85,
        "text-background-padding": "2px",
        width: 18,
        height: 18,
      },
    },
    { selector: "node[?focus]", style: { "background-color": t.accent, "border-color": t.accent, width: 26, height: 26, "font-weight": "bold" } },
    { selector: "node[?upload]", style: { shape: "diamond" } },
    {
      selector: "edge",
      style: {
        width: 2,
        "curve-style": "bezier",
        "line-color": t.parent,
        "target-arrow-color": t.parent,
        "overlay-padding": 8,
      },
    },
    { selector: 'edge[kind = "parent"]', style: { "target-arrow-shape": "triangle", "arrow-scale": 1.1 } },
    { selector: 'edge[kind = "related"]', style: { "line-color": t.related, "line-style": "dotted", width: 2.5 } },
    { selector: 'edge[kind = "sibling"]', style: { "line-color": t.sibling, "line-style": "dashed" } },
    { selector: "edge[?low]", style: { width: 1.25, opacity: 0.55 } },
    { selector: "edge.selected", style: { width: 4, opacity: 1, "underlay-color": t.accent, "underlay-opacity": 0.25, "underlay-padding": 4 } },
    { selector: "node.hover", style: { "border-width": 3, "border-color": t.accent } },
    { selector: "edge.hover", style: { "underlay-color": t.ink2, "underlay-opacity": 0.2, "underlay-padding": 4 } },
  ];
}

function elements(data: GraphData): ElementDefinition[] {
  return [
    ...data.nodes.map((n) => ({ data: { id: n.id, label: n.label, focus: n.focus, upload: n.upload } })),
    ...data.links.map((l) => ({
      data: { id: l.id, source: l.source, target: l.target, kind: l.kind, low: l.low, confidence: l.confidence, ds: l.directionSource },
    })),
  ];
}

const DAGRE = { name: "dagre", rankDir: "TB", nodeSep: 40, rankSep: 60, animate: false } as cytoscape.LayoutOptions;

/** Lay out each family (connected part) as its own top-down tree, then pack the
 * families into rows like words on a page, biggest first. Parents stay above children. */
function packFamilies(cy: Core, width: number, map: boolean): void {
  if (!map) {
    cy.layout(DAGRE).run();
    return;
  }
  const parts = cy.elements().components().sort((a, b) => b.nodes().length - a.nodes().length);
  const gap = 50;
  const rowWidth = Math.max(400, width * 0.6);
  let x = 0;
  let y = 0;
  let rowH = 0;
  for (const part of parts) {
    part.layout(DAGRE).run();
    const bb = part.boundingBox({ includeLabels: true });
    if (x > 0 && x + bb.w > rowWidth) {
      x = 0;
      y += rowH + gap;
      rowH = 0;
    }
    part.nodes().shift({ x: x - bb.x1, y: y - bb.y1 });
    x += bb.w + gap;
    rowH = Math.max(rowH, bb.h);
  }
}

interface Tip {
  x: number;
  y: number;
  text: string;
}

export function Graph({ data, label, selectedLink, onSelectLink, onSelectNode, layout = "tree", className }: Props) {
  const box = useRef<HTMLDivElement>(null);
  const cyRef = useRef<Core | null>(null);
  const [tip, setTip] = useState<Tip | null>(null);
  const handlers = useRef({ onSelectLink, onSelectNode });
  handlers.current = { onSelectLink, onSelectNode };

  useEffect(() => {
    if (!box.current) return;
    const cy = cytoscape({
      container: box.current,
      elements: elements(data),
      style: style(tokens()),
      layout: { name: "preset" },
      minZoom: 0.2,
      maxZoom: 3,
      wheelSensitivity: 0.3,
      boxSelectionEnabled: false,
      autoungrabify: false,
    });
    packFamilies(cy, box.current.clientWidth || 900, layout === "map");
    cy.fit(undefined, 30);
    if (cy.zoom() > 1.6) {
      cy.zoom(1.6);
      cy.center();
    }
    cy.on("tap", "edge", (e) => handlers.current.onSelectLink?.(e.target.id()));
    cy.on("tap", "node", (e) => handlers.current.onSelectNode?.(e.target.id()));
    cy.on("mouseover", "node, edge", (e) => {
      const el = e.target;
      el.addClass("hover");
      const p = e.renderedPosition ?? el.renderedPosition?.() ?? { x: 0, y: 0 };
      let text: string;
      if (el.isNode()) {
        text = `${el.data("label")} (${el.id()})`;
      } else {
        const kind = el.data("kind") as keyof typeof KIND_LABEL;
        const low = el.data("low") ? " · low confidence" : "";
        const ds = kind === "parent" ? ` · direction ${directionSourceLabel(el.data("ds"))}` : "";
        text = `${KIND_LABEL[kind]} · ${pct(el.data("confidence"))}${low}${ds}`;
      }
      setTip({ x: p.x + 12, y: p.y + 12, text });
      if (box.current) box.current.style.cursor = "pointer";
    });
    cy.on("mouseout", "node, edge", (e) => {
      e.target.removeClass("hover");
      setTip(null);
      if (box.current) box.current.style.cursor = "";
    });
    cyRef.current = cy;
    (window as unknown as { __cy?: Core }).__cy = cy; // read by the Playwright tests

    // Re-style when the theme changes, so dark mode uses its own selected steps.
    const restyle = () => cy.style(style(tokens()));
    const mo = new MutationObserver(restyle);
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    const mq = window.matchMedia?.("(prefers-color-scheme: dark)");
    mq?.addEventListener?.("change", restyle);
    return () => {
      mo.disconnect();
      mq?.removeEventListener?.("change", restyle);
      cy.destroy();
      cyRef.current = null;
    };
  }, [data, layout]);

  useEffect(() => {
    const cy = cyRef.current;
    if (!cy) return;
    cy.edges().removeClass("selected");
    if (selectedLink) cy.getElementById(selectedLink).addClass("selected");
  }, [selectedLink, data]);

  return (
    <div className={`tree ${className ?? ""}`} data-testid="graph" data-nodes={data.nodes.length} data-links={data.links.length}>
      <div ref={box} role="img" aria-label={label} style={{ position: "absolute", inset: 0 }} />
      {tip && (
        <div className="tooltip" style={{ left: tip.x, top: tip.y }} aria-hidden="true">
          {tip.text}
        </div>
      )}
    </div>
  );
}

/** The legend: line samples drawn the same way as the graph (colour + line style). */
export function Legend({ showLow = true }: { showLow?: boolean }) {
  const line = (color: string, dash?: string, arrow = false, opacity = 1, width = 2.5) => (
    <svg width="36" height="12" aria-hidden="true">
      <line x1="2" y1="6" x2={arrow ? 26 : 34} y2="6" stroke={color} strokeWidth={width} strokeDasharray={dash} opacity={opacity} />
      {arrow && <polygon points="26,1 34,6 26,11" fill={color} opacity={opacity} />}
    </svg>
  );
  return (
    <ul className="legend" aria-label="Legend">
      <li>{line("var(--kind-parent)", undefined, true)} Parent of (arrow points to the child)</li>
      <li>{line("var(--kind-sibling)", "6 4")} Sibling</li>
      <li>{line("var(--kind-related)", "2 3")} Related, direction unknown</li>
      {showLow && <li>{line("var(--ink-2)", undefined, false, 0.55, 1.25)} Thin and faint: low confidence (below 60%)</li>}
    </ul>
  );
}
