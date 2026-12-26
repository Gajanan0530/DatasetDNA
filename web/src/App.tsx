import { useEffect, useRef, useState } from "react";
import { Link, NavLink, Outlet, createBrowserRouter, createHashRouter, useLocation } from "react-router-dom";

import { DEMO } from "./api";

import { Dataset } from "./pages/Dataset";
import { Home } from "./pages/Home";
import { Lookup } from "./pages/Lookup";
import { MapPage } from "./pages/MapPage";

type Theme = "system" | "light" | "dark";

function useTheme(): [Theme, (t: Theme) => void] {
  const [theme, setTheme] = useState<Theme>(() => (localStorage.getItem("datasetdna.theme") as Theme) || "system");
  useEffect(() => {
    const root = document.documentElement;
    if (theme === "system") root.removeAttribute("data-theme");
    else root.setAttribute("data-theme", theme);
    localStorage.setItem("datasetdna.theme", theme);
  }, [theme]);
  return [theme, setTheme];
}

const TITLES: Record<string, string> = { "/": "Home", "/map": "Map", "/lookup": "Your table" };

function Layout() {
  const [theme, setTheme] = useTheme();
  const loc = useLocation();
  const first = useRef(true);
  useEffect(() => {
    const t = TITLES[loc.pathname] ?? (loc.pathname.startsWith("/dataset/") ? decodeURIComponent(loc.pathname.slice(9)) : "Not found");
    document.title = `${t} · DatasetDNA`;
    // After a page change, move focus to the content so screen readers announce it. Not on
    // the first load, or Tab would skip the skip link.
    if (first.current) first.current = false;
    else document.getElementById("main")?.focus({ preventScroll: true });
  }, [loc.pathname]);
  return (
    <>
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <header className="site-header">
        <div className="inner">
          <Link to="/" className="brand">
            Dataset<span>DNA</span>
          </Link>
          <nav aria-label="Main">
            <ul>
              <li>
                <NavLink to="/" end>
                  Search
                </NavLink>
              </li>
              <li>
                <NavLink to="/map">Map</NavLink>
              </li>
              {!DEMO && (
                <li>
                  <a href="/api/docs">API</a>
                </li>
              )}
            </ul>
          </nav>
          <span className="spacer" />
          <label htmlFor="theme" className="small" style={{ fontWeight: 400 }}>
            Theme
          </label>
          <select id="theme" value={theme} onChange={(e) => setTheme(e.target.value as Theme)}>
            <option value="system">System</option>
            <option value="light">Light</option>
            <option value="dark">Dark</option>
          </select>
        </div>
      </header>
      {DEMO && (
        <div className="demo-banner" role="note" data-testid="demo-banner">
          <div className="inner">
            <strong>Read-only demo.</strong> An index of public OpenML tables, exported from the project's crawl. Uploads and
            feedback are off here; to check your own table,{" "}
            <a href="https://github.com/Gajanan0530/DatasetDNA#quick-start">run DatasetDNA on your machine</a>.
          </div>
        </div>
      )}
      <main id="main" tabIndex={-1}>
        <Outlet />
      </main>
      <footer className="site-footer">
        <div className="inner">
          Links are model output with calibrated confidence, not ground truth. Evidence shows column names and summary figures
          only, never cell values.
        </div>
      </footer>
    </>
  );
}

function NotFound() {
  return (
    <>
      <h1>Page not found</h1>
      <p>
        <Link to="/">Back to search</Link>
      </p>
    </>
  );
}

// GitHub Pages has no fallback for app routes, so the demo uses hash links (/#/map).
export const router = (DEMO ? createHashRouter : createBrowserRouter)([
  {
    element: <Layout />,
    children: [
      { path: "/", element: <Home /> },
      { path: "/dataset/*", element: <Dataset /> },
      { path: "/lookup", element: <Lookup /> },
      { path: "/map", element: <MapPage /> },
      { path: "*", element: <NotFound /> },
    ],
  },
]);
