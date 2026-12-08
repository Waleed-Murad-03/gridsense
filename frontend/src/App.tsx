import AnomalyPage from "./features/anomaly/AnomalyPage";
import ForecastPage from "./features/forecast/ForecastPage";
import KnowledgePage from "./features/knowledge/KnowledgePage";
import OperationsConsole from "./features/agent/OperationsConsole";
import LoginPage from "./features/platform/LoginPage";
import { clearSession, getAccessToken, getSession } from "./shared/api/token";
const modules = [
  { name: "Platform and MLOps", owner: "Waleed", folder: "services/platform" },
  {
    name: "Anomaly detection",
    owner: "Sreedevi",
    folder: "services/anomaly",
    link: "/anomalies",
    action: "Open Anomaly Inbox",
  },
  {
    name: "Load forecasting",
    owner: "Diya",
    folder: "services/forecast",
    link: "/forecast",
    action: "Open Forecast Explorer",
  },
  {
    name: "Knowledge assistant",
    owner: "Lorenzo",
    folder: "services/knowledge",
    link: "/knowledge",
    action: "Open Knowledge Assistant",
  },
  {
    name: "Operations agent",
    owner: "Waleed",
    folder: "services/agent",
    link: "/operations",
    action: "Open Operations Console",
  },
];

function logout() {
  clearSession();
  window.location.assign("/");
}

function App() {
  // Nobody logged in (and no dev token): show the login screen first.
  if (getAccessToken() === null) return <LoginPage />;
  const session = getSession();

  // No router yet: each panel lives at its own path.
  if (window.location.pathname.startsWith("/anomalies")) return <AnomalyPage />;
  if (window.location.pathname.startsWith("/forecast")) return <ForecastPage />;
  if (window.location.pathname.startsWith("/knowledge"))
    return <KnowledgePage />;
  if (window.location.pathname.startsWith("/operations"))
    return <OperationsConsole />;

  return (
    <div className="min-h-screen">
      <header className="bg-esy-dark grid-motif">
        <div className="container-page py-20">
          <div className="flex items-center justify-between">
            <p className="eyebrow">Esyasoft capstone</p>
            {session && (
              <div className="flex items-center gap-3 text-sm text-white/80">
                <span>
                  {session.username} ({session.role})
                </span>
                <button
                  type="button"
                  className="btn-secondary"
                  onClick={logout}
                >
                  Log out
                </button>
              </div>
            )}
          </div>
          <h1 className="mt-3 text-5xl font-bold text-white">GridSense</h1>
          <p className="mt-4 max-w-xl text-lg text-white/70">
            One control-room system for an electricity company, built by our
            team in five parts.
          </p>
        </div>
      </header>

      <main className="container-page py-12">
        <h2 className="text-2xl font-semibold">Modules</h2>
        <div className="mt-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {modules.map((m) => (
            <div key={m.folder} className="card card-hover p-5">
              <span className="chip">{m.folder}/</span>
              <h3 className="mt-3 text-lg font-semibold">{m.name}</h3>
              <p className="mt-1 text-sm text-esy-muted">Owner: {m.owner}</p>
              {m.link && (
                <a href={m.link} className="btn-primary mt-4">
                  {m.action}
                </a>
              )}
            </div>
          ))}
        </div>
      </main>
    </div>
  );
}

export default App;
