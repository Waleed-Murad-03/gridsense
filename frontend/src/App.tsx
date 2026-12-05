const modules = [
  { name: "Platform and MLOps", owner: "Waleed", folder: "platform" },
  { name: "Anomaly detection", owner: "Sreedevi", folder: "machine-learning" },
  { name: "Demand forecasting", owner: "Diya", folder: "deep-learning" },
  { name: "Knowledge assistant", owner: "Lorenzo", folder: "rag" },
  { name: "Operations agent", owner: "Waleed", folder: "agent" },
];

function App() {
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
            </div>
          ))}
        </div>
      </main>
    </div>
  );
}

export default App;
