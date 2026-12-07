import ForecastPage from "./features/forecast/ForecastPage";
import AnomalyPage from "./features/anomaly/AnomalyPage";
import KnowledgePage from "./features/knowledge/KnowledgePage";

const modules = [
  { name: "Platform and MLOps", owner: "Waleed", folder: "services/platform" },
  { name: "Anomaly detection", owner: "Sreedevi", folder: "services/anomaly" },
  { name: "Load forecasting", owner: "Diya", folder: "services/forecast", link: "/forecast", action: "Open Forecast Explorer" },
  { name: "Knowledge assistant", owner: "Lorenzo", folder: "services/knowledge", link: "/knowledge", action: "Open Knowledge Assistant" },
  { name: "Operations agent", owner: "Waleed", folder: "services/agent" },
];

function App() {
  // No router yet: the forecast screen lives at /forecast.
  if (window.location.pathname.startsWith("/anomalies")) return <AnomalyPage />;
  if (window.location.pathname.replace(/\/$/, "") === "/knowledge") return <KnowledgePage />;
  if (window.location.pathname.startsWith("/forecast")) return <ForecastPage />;

  return (
    <div className="min-h-screen">
      <header className="bg-esy-dark grid-motif">
        <div className="container-page py-20">
          <p className="eyebrow">Esyasoft capstone</p>
          <h1 className="mt-3 text-5xl font-bold text-white">GridSense</h1>
          <p className="mt-4 max-w-xl text-lg text-white/70">
            One control-room system for an electricity company, built by our team in five parts.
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
              {m.folder === "services/anomaly" && <a href="/anomalies" className="btn-primary mt-4">Open Anomaly Inbox</a>}
              {m.link && <a href={m.link} className="btn-primary mt-4">Open Forecast Explorer</a>}
              {m.link && <a href={m.link} className="btn-primary mt-4">{m.action}</a>}
            </div>
          ))}
        </div>
      </main>
    </div>
  );
}

export default App;
