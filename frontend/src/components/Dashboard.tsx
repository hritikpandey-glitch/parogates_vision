import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity, AlertTriangle, Armchair, Bell, Boxes, Camera, Cctv, Cpu, Fingerprint, KeyRound, LayoutDashboard,
  ListChecks, LogOut, Menu, Moon, MoreVertical, RefreshCw, ScanEye, ScrollText, ShieldAlert, ShieldCheck,
  Smartphone, Sun, Users, UsersRound, WifiOff,
} from "lucide-react";
import { api, type Dashboard as DashboardData, type EngineResult, type HistoryPoint, type VisionEvent } from "../api";
import { fmtAgo, fmtTime } from "../format";
import { useThroughput } from "./charts";
import { Modal } from "./ui";
import Overview from "../pages/Overview";
import LiveView from "../pages/LiveView";
import Cameras from "../pages/Cameras";
import Events from "../pages/Events";
import Products from "../pages/Products";
import Jobs from "../pages/Jobs";
import System from "../pages/System";
import Logs from "../pages/Logs";
import Licence from "../pages/Licence";
import Workplace from "../pages/office/Workplace";
import Desks from "../pages/office/Desks";
import Phone from "../pages/office/Phone";
import HeadCount from "../pages/office/HeadCount";
import Grouping from "../pages/office/Grouping";
import Attendance from "../pages/office/Attendance";
import EngineEvents from "../pages/office/EngineEvents";
import AiCameras from "../pages/office/AiCameras";

const POLL_MS = 3000;
const HISTORY_MS = 30 * 60 * 1000;
const MAX_EVENTS = 3000;

/** Everything a page gets: the latest poll plus the rolling client-side buffers. */
export interface Ctx {
  data: DashboardData;
  history: HistoryPoint[];
  events: VisionEvent[];
  results: EngineResult[];          // cloud-configured AI events (office etc.), newest last
  throughput: ReturnType<typeof useThroughput>;
  licensed: (code: string) => boolean;
  go: (route: Route) => void;
  notify: (msg: string) => void;
  checkLicence: () => void;
  askLogout: () => void;
}

type Route = "overview" | "live" | "cameras" | "events" | "products" | "jobs" | "system" | "logs" | "licence"
  | "desks" | "phone" | "headcount" | "grouping" | "attendance";
type NavItem = { id: Route; label: string; icon: React.ReactNode; tag?: string };

export const OFFICE_CODES = ["head_count", "desk_working_time", "away_from_desk", "mobile_phone_usage", "office_grouping",
  "employee_attendance", "unknown_person_detected"];
const PRODUCT_CODES = ["product_counting", "product_rejected"];
const ALL_ROUTES = new Set<Route>(["overview", "live", "cameras", "events", "products", "jobs", "system", "logs", "licence",
  "desks", "phone", "headcount", "grouping", "attendance"]);

/** The menu follows the licence: an office licence gets the workplace pages, a product licence the production
 * pages; every device gets live view, cameras, events and the device pages. */
function buildNav(data: DashboardData | null): { group: string; items: NavItem[] }[] {
  const codes = new Set((data?.licence.events ?? []).map((e) => e.code));
  const ind = new Set(data?.licence.industries ?? []);
  const has = (c: string) => codes.has(c);
  const office = ind.has("office") || ind.has("corporate") || OFFICE_CODES.some(has);
  const production = PRODUCT_CODES.some(has);
  const nav: { group: string; items: NavItem[] }[] = [
    { group: "Monitor", items: [
      { id: "overview", label: office && !production ? "Workplace overview" : "Overview", icon: <LayoutDashboard size={17} /> },
      { id: "live", label: "Live view", icon: <Cctv size={17} /> },
    ] },
  ];
  if (office) {
    const items: NavItem[] = [];
    if (has("desk_working_time") || has("away_from_desk")) items.push({ id: "desks", label: "Desks & working time", icon: <Armchair size={17} /> });
    if (has("mobile_phone_usage")) items.push({ id: "phone", label: "Phone usage", icon: <Smartphone size={17} /> });
    if (has("head_count")) items.push({ id: "headcount", label: "Head count", icon: <Users size={17} /> });
    if (has("office_grouping")) items.push({ id: "grouping", label: "Office grouping", icon: <UsersRound size={17} /> });
    if (has("employee_attendance") || has("unknown_person_detected"))
      items.push({ id: "attendance", label: "Attendance", icon: <Fingerprint size={17} />, tag: "setup" });
    nav.push({ group: "Workplace", items });
  }
  nav.push({ group: "Analytics", items: [
    { id: "cameras", label: "Cameras", icon: <Camera size={17} /> },
    { id: "events", label: "Events & alerts", icon: <Bell size={17} /> },
    ...(production ? [{ id: "products" as Route, label: "Products", icon: <Boxes size={17} /> }] : []),
  ] });
  nav.push({ group: "Operations", items: [
    ...(production ? [{ id: "jobs" as Route, label: "Jobs", icon: <ListChecks size={17} /> }] : []),
    { id: "logs", label: "Activity log", icon: <ScrollText size={17} /> },
  ] });
  nav.push({ group: "Device", items: [
    { id: "system", label: "System health", icon: <Cpu size={17} /> },
    { id: "licence", label: "Licence", icon: <KeyRound size={17} /> },
  ] });
  return nav;
}

function useRoute() {
  const read = () => {
    const r = window.location.hash.replace(/^#\/?/, "") as Route;
    return ALL_ROUTES.has(r) ? r : "overview";
  };
  const [route, setRoute] = useState<Route>(read);
  useEffect(() => {
    const on = () => setRoute(read());
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  const go = useCallback((r: Route) => { window.location.hash = `/${r}`; window.scrollTo(0, 0); }, []);
  return [route, go] as const;
}

function useTheme() {
  const [theme, setTheme] = useState<"light" | "dark">(() => {
    try {
      const t = localStorage.getItem("pv-theme");
      if (t === "light" || t === "dark") return t;
    } catch { /* storage unavailable */ }
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  });
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem("pv-theme", theme); } catch { /* storage unavailable */ }
  }, [theme]);
  return [theme, () => setTheme((t) => (t === "dark" ? "light" : "dark"))] as const;
}

export default function Dashboard({ onUnlicensed }: { onUnlicensed: () => void }) {
  const [data, setData] = useState<DashboardData | null>(null);
  const [history, setHistory] = useState<HistoryPoint[]>([]);
  const [events, setEvents] = useState<VisionEvent[]>([]);
  const [results, setResults] = useState<EngineResult[]>([]);
  const [offline, setOffline] = useState(false);
  const [menu, setMenu] = useState(false);
  const [drawer, setDrawer] = useState(false);
  const [logoutOpen, setLogoutOpen] = useState(false);
  const [loggingOut, setLoggingOut] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [theme, toggleTheme] = useTheme();
  const [route, go] = useRoute();
  const lastT = useRef(0);
  const lastSeq = useRef(0);
  const lastResult = useRef(0);

  const load = useCallback(async () => {
    try {
      const d = await api.dashboard(lastT.current, lastSeq.current, lastResult.current);
      setOffline(false);
      setData(d);
      if (!d.connection.connected) { onUnlicensed(); return; }
      if (d.history.length) {
        lastT.current = d.history[d.history.length - 1].t;
        setHistory((h) => [...h, ...d.history].filter((p) => p.t >= lastT.current - HISTORY_MS));
      }
      if (d.eventSeq < lastSeq.current) { // service restarted: its event numbering began again
        lastSeq.current = 0;
        setEvents([]);
      } else if (d.events.length) {
        lastSeq.current = d.events[d.events.length - 1].seq;
        setEvents((e) => [...e, ...d.events].slice(-MAX_EVENTS));
      }
      if (d.engine.resultSeq < lastResult.current) {   // restarted: the reply carries everything kept
        setResults(d.engine.results);
      } else if (d.engine.results.length) {
        setResults((r) => [...r, ...d.engine.results].slice(-MAX_EVENTS));
      }
      lastResult.current = d.engine.resultSeq;
    } catch {
      setOffline(true);
    }
  }, [onUnlicensed]);

  useEffect(() => {
    load();
    const id = setInterval(load, POLL_MS);
    return () => clearInterval(id);
  }, [load]);

  const throughput = useThroughput(history);

  const notify = useCallback((msg: string) => {
    setNotice(msg);
    setTimeout(() => setNotice((n) => (n === msg ? null : n)), 4000);
  }, []);

  const checkLicence = useCallback(async () => {
    setMenu(false);
    try {
      await api.verifyLicence();
      notify("Licence checked with the cloud");
    } catch (e) {
      notify((e as Error).message);
    }
    load();
  }, [load, notify]);

  const askLogout = useCallback(() => { setMenu(false); setDrawer(false); setLogoutOpen(true); }, []);

  async function logout() {
    setLoggingOut(true);
    try {
      await api.logout();
      window.location.replace(api.setupUrl); // fresh device: the activation file must be uploaded again
    } catch (e) {
      setLoggingOut(false);
      setLogoutOpen(false);
      notify(`Logout failed: ${(e as Error).message}`);
    }
  }

  const licensedCodes = useMemo(() => new Set((data?.licence.events ?? []).map((e) => e.code)), [data?.licence.events]);
  const licensed = useCallback((c: string) => licensedCodes.has(c), [licensedCodes]);
  const nav = useMemo(() => buildNav(data), [data?.licence.events, data?.licence.industries]); // eslint-disable-line react-hooks/exhaustive-deps
  const ctx = useMemo<Ctx | null>(() => data && ({ data, history, events, results, throughput, licensed, go, notify,
    checkLicence, askLogout }), [data, history, events, results, throughput, licensed, go, notify, checkLicence, askLogout]);

  if (!data || !ctx) {
    return <div className="center-screen"><RefreshCw className="spin" size={20} />Loading dashboard…</div>;
  }

  const { connection, health, limits } = data;
  const dev = health.device;
  const tempHot = dev.tempC != null && dev.tempC >= limits.overheatC;
  const diskLow = health.diskFreeGb < limits.diskLowGb;
  const running = data.jobs.filter((j) => j.status === "running").length;
  const hourAgo = Date.now() - 3600_000;
  const recentAlerts = events.filter((e) => e.kind === "alert" && Date.parse(e.at) > hourAgo).length
    + results.filter((r) => r.kind === "alert" && Date.parse(r.occurredAt) > hourAgo).length;
  const office = data.engine.office;
  const awayNow = office.filter((o) => o.eventCode === "away_from_desk").flatMap((o) => o.items).filter((s) => !s.occupied).length;
  const phoneNow = office.filter((o) => o.eventCode === "mobile_phone_usage").flatMap((o) => o.items).filter((s) => s.onPhone).length;
  const onlineCams = data.engine.cameras.filter((c) => c.status === "online").length;
  const badge: Partial<Record<Route, React.ReactNode>> = {
    live: running || onlineCams ? <span className="nav-badge live"><span className="live-dot" />{running + onlineCams}</span> : null,
    events: recentAlerts ? <span className="nav-badge warn">{recentAlerts}</span> : null,
    desks: awayNow ? <span className="nav-badge bad">{awayNow} away</span> : null,
    phone: phoneNow ? <span className="nav-badge bad">{phoneNow}</span> : null,
    licence: !connection.licensed ? <span className="nav-badge bad">!</span>
      : connection.state === "grace" ? <span className="nav-badge warn">!</span> : null,
  };

  const officeOnly = nav.some((g) => g.group === "Workplace") && !licensed("product_counting");
  const page = {
    overview: officeOnly ? <Workplace {...ctx} /> : <Overview {...ctx} />, live: <LiveView {...ctx} />,
    cameras: licensed("product_counting") ? <Cameras {...ctx} /> : <AiCameras {...ctx} />,
    desks: <Desks {...ctx} />, phone: <Phone {...ctx} />, headcount: <HeadCount {...ctx} />, grouping: <Grouping {...ctx} />,
    attendance: <Attendance {...ctx} />,
    events: licensed("product_counting") ? <Events {...ctx} /> : <EngineEvents {...ctx} />, products: <Products {...ctx} />, jobs: <Jobs {...ctx} />,
    system: <System {...ctx} />, logs: <Logs />, licence: <Licence {...ctx} />,
  }[route];

  return (
    <div className="shell">
      <aside className={`sidebar ${drawer ? "open" : ""}`}>
        <div className="brand">
          {connection.hasLogo
            ? <img className="brand-logo" src={api.logoUrl} alt="" />
            : <div className="brand-mark"><ScanEye size={20} /></div>}
          <div style={{ minWidth: 0 }}>
            <div className="brand-name">{connection.companyName ?? "easycomm AI"}</div>
            <div className="brand-sub">{data.licence.industries.length
              ? `${data.licence.industries.map((s) => s[0].toUpperCase() + s.slice(1)).join(" · ")} AI server` : "On-prem AI server"}</div>
          </div>
        </div>
        <nav className="nav" aria-label="Dashboard sections">
          {nav.map((g) => (
            <div key={g.group} className="nav-group">
              <div className="nav-title">{g.group}</div>
              {g.items.map((i) => (
                <a key={i.id} href={`#/${i.id}`} className={`nav-item ${route === i.id ? "active" : ""}`}
                  aria-current={route === i.id ? "page" : undefined} onClick={() => setDrawer(false)}>
                  {i.icon}<span className="grow">{i.label}</span>{badge[i.id] ?? (i.tag && <span className="nav-badge">{i.tag}</span>)}
                </a>
              ))}
            </div>
          ))}
        </nav>
        <div className="sidebar-foot">
          <div className="sidebar-licence">
            {connection.licensed
              ? <ShieldCheck size={15} color="var(--good)" />
              : <ShieldAlert size={15} color="var(--critical)" />}
            <span>
              {connection.licensed ? `Licensed until ${fmtTime(connection.expiresAt)}` : `Licence ${connection.state}`}
              <small>Checked {fmtAgo(connection.lastSyncAt)}</small>
            </span>
          </div>
          <button className="nav-item nav-logout" onClick={askLogout}><LogOut size={17} /><span className="grow">Log out device</span></button>
        </div>
      </aside>
      {drawer && <div className="drawer-back" onClick={() => setDrawer(false)} />}

      <div className="content">
        <header className="topbar">
          <button className="btn btn-icon nav-toggle" aria-label="Open menu" onClick={() => setDrawer(true)}><Menu size={17} /></button>
          <div className="grow" />
          {notice && <span className="pill pill-info">{notice}</span>}
          <div className="topbar-meta">
            {offline ? <span className="pill pill-bad"><WifiOff size={13} />Service offline</span>
              : !connection.licensed ? <a className="pill pill-bad" href="#/licence"><ShieldAlert size={13} />Licence {connection.state}</a>
              : connection.state === "grace" ? <a className="pill pill-warn" href="#/licence"><WifiOff size={13} />Offline grace</a>
              : <a className="pill pill-good" href="#/licence"><span className="dot" />Licensed</a>}
            <span className="pill hide-sm" title={connection.cloudUrl ?? ""}>{connection.deviceId.slice(0, 12)}…</span>
          </div>
          <div className="topbar-actions">
            <button className="btn btn-icon" onClick={toggleTheme} aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}>
              {theme === "dark" ? <Sun size={17} /> : <Moon size={17} />}
            </button>
            <div className="menu">
              <button className="btn btn-icon" aria-label="More actions" aria-expanded={menu} onClick={() => setMenu((m) => !m)}>
                <MoreVertical size={17} />
              </button>
              {menu && (
                <div className="menu-pop" role="menu">
                  <button role="menuitem" onClick={checkLicence}><ShieldCheck size={15} />Check licence now</button>
                  <button role="menuitem" onClick={() => { setMenu(false); api.syncCatalog().then(() => notify("Catalog sync requested")).catch(() => {}); }}>
                    <RefreshCw size={15} />Sync catalog now</button>
                  <div className="sep" />
                  <a role="menuitem" href={api.setupUrl}><KeyRound size={15} />Licence &amp; setup</a>
                  <button role="menuitem" className="danger" onClick={askLogout}><LogOut size={15} />Log out device</button>
                </div>
              )}
            </div>
          </div>
        </header>

        <main className="main" onClick={() => menu && setMenu(false)}>
          {offline && (
            <div className="banner banner-error"><WifiOff size={16} />
              <span className="grow">Lost contact with the vision service on this device. Showing the last data received.</span></div>
          )}
          {!offline && !connection.licensed && (
            <div className="banner banner-error"><ShieldAlert size={16} />
              <span className="grow">Licence {connection.state}: no video is processed. {connection.lastError ?? ""}</span>
              <a className="btn" href={api.setupUrl}><KeyRound size={14} />Open setup</a></div>
          )}
          {!offline && connection.state === "grace" && (
            <div className="banner banner-warn"><AlertTriangle size={16} />
              <span className="grow">The cloud at {connection.cloudUrl} cannot be reached ({connection.lastError}). The device keeps working until {fmtTime(connection.graceEndsAt)}. Last successful check: {fmtAgo(connection.lastSyncAt)}.</span>
              <button className="btn" onClick={checkLicence}><RefreshCw size={14} />Retry</button></div>
          )}
          {(tempHot || diskLow) && (
            <div className="banner banner-warn"><AlertTriangle size={16} />
              <span className="grow">
                {tempHot && `Device is hot: ${dev.tempC} °C (limit ${limits.overheatC} °C). `}
                {diskLow && `Low disk space: ${health.diskFreeGb} GB free.`}
              </span></div>
          )}

          {page}

          <div className="foot-note">
            <Activity size={12} style={{ verticalAlign: -2 }} /> Live data, refreshed every {POLL_MS / 1000}s · charts cover the last 30 minutes
          </div>
        </main>
      </div>

      {logoutOpen && (
        <Modal title="Log out this AI server?" onClose={() => !loggingOut && setLogoutOpen(false)}
          actions={<>
            <button className="btn" onClick={() => setLogoutOpen(false)} disabled={loggingOut}>Cancel</button>
            <button className="btn btn-danger-solid" onClick={logout} disabled={loggingOut}>
              {loggingOut ? <RefreshCw size={14} className="spin" /> : <LogOut size={14} />}Log out
            </button>
          </>}>
          <p>The licence for <b>{connection.companyName ?? "this company"}</b> is removed from this device and every running job stops.</p>
          <p>To use the device again you have to upload an activation file on the setup page.</p>
          <p className="muted">The cloud keeps this licence bound to the device until an admin resets it there.</p>
        </Modal>
      )}
    </div>
  );
}
