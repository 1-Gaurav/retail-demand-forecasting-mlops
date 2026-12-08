import React, { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { siApacheairflow, siFastapi, siGrafana, siMlflow, siPrometheus, siRay } from 'simple-icons';
import './style.css';

const logos = { airflow: siApacheairflow, api: siFastapi, grafana: siGrafana,
  mlflow: siMlflow, prometheus: siPrometheus, ray: siRay };
const icons = {
  overview: 'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
  results: 'M3 3v18h18 M6 15l4-5 4 3 6-7',
  logs: 'M4 6l5 6-5 6 M11 18h8',
  settings: 'M4 6h16 M4 12h16 M4 18h16 M8 4v4 M15 10v4 M10 16v4',
  menu: 'M3 6h18 M3 12h18 M3 18h18',
  play: 'M8 5l12 7-12 7z', stop: 'M6 6h12v12H6z',
  restart: 'M5 8a8 8 0 1 1-1 8 M5 3v6h6',
  external: 'M13 4h7v7 M20 4l-9 9 M10 5H5v14h14v-5',
  download: 'M12 3v12 M7 10l5 5 5-5 M4 17v4h16v-4',
  full: 'M9 4H4v5 M15 4h5v5 M20 15v5h-5 M4 15v5h5',
  check: 'M5 12l4 4L19 6', sun: 'M12 2v2 M12 20v2 M2 12h2 M20 12h2 M5 5l2 2 M17 17l2 2 M19 5l-2 2 M7 17l-2 2 M16 12a4 4 0 1 1-8 0 4 4 0 0 1 8 0',
};

function Icon({ name, size = 18 }) {
  return <svg aria-hidden="true" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round"><path d={icons[name]} /></svg>;
}

function Button({ icon, children, kind, ...props }) {
  return <button className={'button ' + (kind ?? '')} {...props}>{icon && <Icon name={icon} />}{children}</button>;
}

function usePreference(key, fallback) {
  const [value, setValue] = useState(() => {
    try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; }
  });
  useEffect(() => { try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* storage unavailable */ } }, [key, value]);
  return [value, setValue];
}

async function api(endpoint, action = false) {
  const response = await fetch('/api/' + endpoint, action ? { method: 'POST', headers: { 'X-MLOps-Launcher': '1' } } : {});
  const body = await response.json();
  if (!response.ok) throw new Error(body.error ?? 'The request failed.');
  return body;
}

async function readState() {
  if (!PUBLIC_DEPLOYMENT) return api('state');
  const response = await fetch('/health', { cache: 'no-store', signal: AbortSignal.timeout(60000) });
  const health = await response.json();
  if (!response.ok || health.status !== 'ok') throw new Error('Prediction API unavailable');
  return {
    phase: { state: 'ready', message: 'Cloud prediction API ready. Local infrastructure controls are unavailable here.' },
    logs: [],
    steps: [],
    services: [{ id: 'api', name: 'FastAPI', role: 'Live SKU forecasts', state: 'healthy',
      detail: health.models + ' trained models', url: '/docs' }],
  };
}

function StateDot({ state }) {
  return <span className={'state-dot ' + state} />;
}

function ServiceCard({ service }) {
  const logo = logos[service.id];
  const status = { healthy: 'Healthy', starting: 'Starting', unhealthy: 'Unhealthy', exited: 'Stopped', created: 'Stopped', unknown: 'Unavailable' }[service.state] ?? service.state;
  return <article className="service-card">
    <div className="service-top">
      <span className="tech-mark" style={{ color: '#' + logo.hex }}><svg aria-hidden="true" viewBox="0 0 24 24"><path fill="currentColor" d={logo.path} /></svg></span>
      <span className={'service-status ' + service.state} title={service.detail}><StateDot state={service.state} />{status}</span>
    </div>
    <h3>{service.name}</h3><p>{service.role}</p>
    <a href={service.url} target="_blank" rel="noreferrer">{PUBLIC_DEPLOYMENT ? 'Open API docs' : 'Open dashboard'} <Icon name="external" size={14} /></a>
  </article>;
}

function Forecast({ result, onSku }) {
  const [split, setSplit] = useState('test');
  const [cursor, setCursor] = useState(null);
  const points = result.samples.filter(row => split === 'both' || row.split === split);
  const index = Math.min(cursor ?? points.length - 1, points.length - 1);
  const point = points[index];
  if (!point) return null;
  const width = 900, height = 255, left = 43, right = 15, top = 15, bottom = 224;
  const max = Math.max(10, Math.ceil(Math.max(...points.flatMap(row => [row.actual, row.forecast])) / 20) * 20);
  const x = i => left + (width - left - right) * i / Math.max(1, points.length - 1);
  const y = value => bottom - (bottom - top) * value / max;
  const line = key => points.map((row, i) => `${x(i)},${y(row[key])}`).join(' ');
  const location = event => {
    const bounds = event.currentTarget.getBoundingClientRect();
    const position = (event.clientX - bounds.left) * width / bounds.width;
    setCursor(Math.max(0, Math.min(points.length - 1, Math.round((position - left) / (width - left - right) * (points.length - 1)))));
  };
  return <section className="panel forecast" aria-label="Forecast chart">
    <div className="section-bar"><div><h2>Actual vs. forecast</h2><p>Daily demand for the selected SKU</p></div>
      <div className="filters"><label>SKU <select value={result.selected} onChange={event => { setCursor(null); onSku(event.target.value); }}>
        {result.skus.map(sku => <option key={sku}>{sku}</option>)}</select></label>
      <label>Split <select value={split} onChange={event => { setSplit(event.target.value); setCursor(null); }}>
        <option value="test">Test</option><option value="validation">Validation</option><option value="both">Both</option></select></label></div>
    </div>
    <div className="chart-legend"><span><i />Actual</span><span className="red"><i />Forecast</span><span className="chart-reading">{point.date} · {point.actual} actual · {point.forecast.toFixed(1)} forecast</span></div>
    <svg tabIndex="0" role="img" aria-label="Daily actual and predicted demand. Use arrow keys to inspect points." viewBox={`0 0 ${width} ${height}`}
      onPointerMove={location} onKeyDown={event => {
        if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
          event.preventDefault();
          setCursor(Math.max(0, Math.min(points.length - 1, index + (event.key === 'ArrowLeft' ? -1 : 1))));
        }
      }}>
      {[0, 1, 2, 3, 4].map(tick => <g key={tick}><line className="gridline" x1={left} x2={width-right} y1={y(max*tick/4)} y2={y(max*tick/4)} /><text x="6" y={y(max*tick/4)+4}>{Math.round(max*tick/4)}</text></g>)}
      {[0, .25, .5, .75, 1].map(part => {
        const i = Math.round(part*(points.length-1));
        return <text key={part} x={x(i)} y="247" textAnchor={part === 0 ? 'start' : part === 1 ? 'end' : 'middle'}>{points[i].date}</text>;
      })}
      <polyline className="actual-line" points={line('actual')} /><polyline className="forecast-line" points={line('forecast')} />
      <line className="cursor-line" x1={x(index)} x2={x(index)} y1={top} y2={bottom} />
      <circle className="cursor-dot" cx={x(index)} cy={y(point.forecast)} r="4" />
    </svg>
  </section>;
}

function LogPanel({ logs }) {
  const [filter, setFilter] = useState('');
  const [follow, setFollow] = useState(true);
  const stream = useRef(null);
  useEffect(() => { if (follow && stream.current) stream.current.scrollTop = stream.current.scrollHeight; }, [logs, follow]);
  return <section className="panel log-panel">
    <div className="section-bar"><div><h2>Live logs</h2><p>{PUBLIC_DEPLOYMENT ? 'Local logs are available on the workstation.' : 'Launcher and Compose output'}</p></div>
      <div className="filters"><input aria-label="Filter logs" placeholder="Filter logs" value={filter} onChange={event => setFilter(event.target.value)} />
        <label><input type="checkbox" checked={follow} onChange={event => setFollow(event.target.checked)} /> Follow</label></div>
    </div>
    <div ref={stream} className="log-stream" tabIndex="0" aria-label="Log output">
      {!logs.length && <p>{PUBLIC_DEPLOYMENT ? 'No public logs.' : 'Waiting for launcher activity.'}</p>}
      {logs.filter(row => row.text.toLowerCase().includes(filter.toLowerCase())).map(row => <div key={row.id}><time>{new Date(row.time).toLocaleTimeString()}</time><span>{row.text}</span></div>)}
    </div>
  </section>;
}

const pages = [['overview', 'Overview'], ['results', 'Final results'], ['logs', 'Live logs'], ['settings', 'Appearance']];

function publicPage() {
  const section = window.location.hash.slice(1);
  return pages.some(([id]) => id === section) ? section : 'overview';
}

function LiveForecast({ sku }) {
  const [pending, setPending] = useState(false);
  const [prediction, setPrediction] = useState(null);
  const [error, setError] = useState('');

  async function submit(event) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const values = form.get('history').split(',').map(value => value.trim());
    setPrediction(null);
    if (values.length !== 14 || values.some(value => !value || !Number.isFinite(Number(value)) || Number(value) < 0)) {
      setError('Enter 14 nonnegative daily demand values, oldest first.');
      return;
    }
    setError('');
    setPending(true);
    try {
      const payload = {
        sku_id: sku, price: Number(form.get('price')), promotion: Number(form.get('promotion')),
        history: values.map(Number),
      };
      if (form.get('forecast_date')) payload.forecast_date = form.get('forecast_date');
      const response = await fetch('/predict', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload), signal: AbortSignal.timeout(60000),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Check the forecast inputs and retry.');
      setPrediction(data);
    } catch (failure) {
      setError(failure.message);
    } finally {
      setPending(false);
    }
  }

  return <form className="panel settings live-forecast" onSubmit={submit}>
    <h2>Live XGBoost forecast</h2>
    <p>Forecast for {sku}. Choose a different SKU in the chart above.</p>
    <div><label htmlFor="forecast-price">Price</label><input id="forecast-price" name="price" type="number" min="0.01" step="any" required /></div>
    <div><label htmlFor="forecast-promotion">Promotion</label><select id="forecast-promotion" name="promotion"><option value="0">No</option><option value="1">Yes</option></select></div>
    <div><label htmlFor="forecast-date">Forecast date (defaults to today)</label><input id="forecast-date" name="forecast_date" type="date" /></div>
    <div><label htmlFor="forecast-history">Previous 14 daily demands, comma-separated and oldest first</label><input id="forecast-history" name="history" maxLength={512} required /></div>
    <Button kind="primary" type="submit" disabled={pending}>{pending ? 'Forecasting…' : 'Predict demand'}</Button>
    {error && <p role="alert">{error}</p>}
    {prediction && <output aria-live="polite">{prediction.sku_id} · {prediction.forecast_date} · Predicted demand: {prediction.predicted_sales.toFixed(2)}</output>}
  </form>;
}

function App() {
  const [page, setPage] = useState(() => PUBLIC_DEPLOYMENT ? publicPage() : 'overview');
  const [collapsed, setCollapsed] = usePreference('mlops-sidebar-collapsed', false);
  const [theme, setTheme] = usePreference('mlops-theme', 'system');
  const [brightness, setBrightness] = usePreference('mlops-brightness', 100);
  const [full, setFull] = useState(false);
  const [state, setState] = useState({ phase: { state: 'working', message: PUBLIC_DEPLOYMENT ? 'Connecting to the prediction API' : 'Connecting to the launcher' }, services: [], logs: [], steps: [] });
  const [result, setResult] = useState(null);
  const [sku, selectSku] = useState('');
  const [notice, setNotice] = useState('');
  const [confirmation, setConfirmation] = useState(null);
  const [connected, setConnected] = useState(true);
  const [busy, setBusy] = useState(false);
  const [resultError, setResultError] = useState('');

  useEffect(() => {
    if (!PUBLIC_DEPLOYMENT) return;
    const update = () => setPage(publicPage());
    window.addEventListener('hashchange', update);
    return () => window.removeEventListener('hashchange', update);
  }, []);

  useEffect(() => {
    let active = true;
    let timer;
    async function tick() {
      try {
        const next = await readState();
        if (active) { setState(next); setConnected(true); }
      } catch {
        if (active) {
          setConnected(false);
          if (PUBLIC_DEPLOYMENT) setState(current => ({ ...current, services: [],
            phase: { state: 'error', message: 'Prediction API unavailable. Refresh health to retry.' } }));
        }
      } finally {
        if (active && !PUBLIC_DEPLOYMENT) timer = setTimeout(tick, 1200);
      }
    }
    tick();
    return () => { active = false; clearTimeout(timer); };
  }, []);

  useEffect(() => {
    let active = true;
    api('results?sku=' + encodeURIComponent(sku))
      .then(data => { if (active) { setResult(data.result); setResultError(''); } })
      .catch(error => { if (active) setResultError(error.message); });
    return () => { active = false; };
  }, [sku, state.phase.id, connected]);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    document.documentElement.style.setProperty('--brightness', brightness + '%');
  }, [theme, brightness]);
  useEffect(() => {
    const changed = () => setFull(Boolean(document.fullscreenElement));
    document.addEventListener('fullscreenchange', changed);
    return () => document.removeEventListener('fullscreenchange', changed);
  }, []);

  async function action(name) {
    setBusy(true);
    setNotice('');
    try {
      if (PUBLIC_DEPLOYMENT) {
        if (name === 'dashboards') window.open('/docs', '_blank', 'noopener,noreferrer');
        if (name === 'refresh') {
          setState(await readState());
          setConnected(true);
        }
        return;
      }
      const data = await api('action/' + name, true);
      if (name === 'refresh') setState(current => ({ ...current, services: data.services }));
      else if (name !== 'dashboards') setState(await api('state'));
    } catch (error) {
      if (PUBLIC_DEPLOYMENT && name === 'refresh') {
        setConnected(false);
        setState(current => ({ ...current, services: [],
          phase: { state: 'error', message: 'Prediction API unavailable. Refresh health to retry.' } }));
      }
      setNotice(error.message);
    }
    finally { setBusy(false); }
  }

  async function toggleFull() {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await document.documentElement.requestFullscreen();
    } catch (error) { setNotice(error.message); }
  }

  function navigate(target) {
    if (PUBLIC_DEPLOYMENT) window.location.hash = target === 'overview' ? '' : target;
    setPage(target);
    window.scrollTo(0, 0);
  }

  const healthy = state.services.filter(service => service.state === 'healthy').length;
  const disabled = PUBLIC_DEPLOYMENT || busy || Boolean(state.operation) || !connected;
  const cloudStatus = {
    ready: ['healthy', 'Cloud API ready'],
    error: ['unhealthy', 'Cloud API unavailable'],
  }[state.phase.state] ?? ['starting', 'Connecting to cloud API'];
  const [statusColor, statusLabel] = PUBLIC_DEPLOYMENT ? cloudStatus
    : [healthy === 6 ? 'healthy' : 'starting', healthy + ' / 6 services ready'];
  const test = result?.metrics.find(metric => metric.split === 'test');
  const summary = result?.summary;
  const phases = ['wsl', 'docker', 'compose', 'ray', 'services', 'health'];
  const actions = [
    ['start', 'play', 'Start All Services'], ['pipeline', 'results', 'Run New Pipeline'],
    ['stop', 'stop', 'Stop All Services'], ['restart', 'restart', 'Restart Services'],
  ];

  return <div className={'app ' + (collapsed ? 'collapsed' : '')}>
    <aside>
      <div className="brand"><div className="brand-image"><img src="/sigmoid-logo.png" alt="Sigmoid" /></div><span>MLOps Control Center</span></div>
      <nav aria-label="Launcher sections">{pages.map(([id, label]) =>
        <button key={id} className={page === id ? 'selected' : ''} aria-current={page === id ? 'page' : undefined} title={label} onClick={() => navigate(id)}>
          <Icon name={id} /><span>{label}</span>
        </button>)}</nav>
      <div className="sidebar-foot"><StateDot state={PUBLIC_DEPLOYMENT ? (state.phase.state === 'ready' ? 'healthy' : 'unknown') : connected ? 'healthy' : 'unhealthy'} /><span>{PUBLIC_DEPLOYMENT ? 'Render deployment' : connected ? 'Launcher connected' : 'Launcher offline'}</span></div>
    </aside>
    <main>
      <header><button className="icon-button" title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'} aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'} onClick={() => setCollapsed(!collapsed)}><Icon name="menu" /></button>
        <span className="breadcrumb">MLOps <b>/</b> {pages.find(([id]) => id === page)[1]}</span>
        <div className="header-actions"><button className="icon-button" aria-label="Appearance settings" title="Appearance settings" onClick={() => navigate('settings')}><Icon name="sun" /></button>
        <button className="icon-button" title={full ? 'Exit fullscreen' : 'Presentation fullscreen'} aria-label={full ? 'Exit fullscreen' : 'Presentation fullscreen'} onClick={toggleFull}><Icon name="full" /></button></div>
      </header>
      <div className="content">
        {!connected && <div className="alert" role="status">{PUBLIC_DEPLOYMENT ? 'The prediction API is unavailable.' : 'The launcher backend is offline. Reconnecting…'}</div>}
        {notice && <div className="alert" role="alert">{notice}<button onClick={() => setNotice('')} aria-label="Dismiss error">×</button></div>}
        {page === 'overview' && <>
          <section className="hero">
            <div className="hero-copy"><div className="hero-status"><StateDot state={statusColor} />{statusLabel}</div>
              <h1>MLOps Control Center</h1><p>{PUBLIC_DEPLOYMENT ? 'Historical SKU evaluation and live XGBoost predictions.' : 'Manage the local SKU forecasting stack.'}</p>
              <div className="hero-actions"><Button icon="results" kind="primary" onClick={() => navigate('results')}>View Final Results</Button><Button icon="external" onClick={() => action('dashboards')} disabled={(!PUBLIC_DEPLOYMENT && !connected) || busy}>{PUBLIC_DEPLOYMENT ? 'Open Prediction API' : 'Open All Dashboards'}</Button></div>
            </div>
            <div className="hero-visual" aria-hidden="true"><svg viewBox="0 0 460 200"><defs><linearGradient id="hero-stroke"><stop stopColor="#eb455b" stopOpacity=".08" /><stop offset="1" stopColor="#eb455b" /></linearGradient></defs>
              {[0, 1, 2, 3, 4, 5].map(i => <path key={i} d={`M0 ${130+i*9} C95 ${160+i*9} 126 ${45+i*14} 217 ${83+i*9} S338 ${194-i*10} 460 ${25+i*15}`} fill="none" stroke="url(#hero-stroke)" strokeWidth="1.5" />)}
            </svg></div>
          </section>
          <div className="kpi-grid">
            <div className="kpi"><span>Trained SKU models</span><strong>{summary?.trained_skus ?? '—'}</strong></div>
            <div className="kpi"><span>Test WAPE</span><strong>{test ? Number(test.wape).toFixed(2) + '%' : '—'}</strong></div>
            <div className="kpi"><span>Ray workers</span><strong>{summary?.unique_ray_workers ?? '—'}</strong></div>
            <div className="kpi"><span>Pipeline time</span><strong>{summary ? (Number(summary.pipeline_seconds) / 60).toFixed(1) + ' min' : '—'}</strong></div>
          </div>
          <section className="panel operations">
            <div className="section-bar"><div><h2>Infrastructure</h2><p role="status"><StateDot state={state.phase.state === 'ready' ? 'healthy' : state.phase.state === 'error' ? 'unhealthy' : state.operation ? 'starting' : 'unknown'} />{state.phase.message}</p></div>
              <Button icon="restart" onClick={() => action('refresh')} disabled={busy || (!PUBLIC_DEPLOYMENT && !connected)}>Refresh Health</Button></div>
            {state.operation && <div className="progress-track" aria-label="Startup progress"><div style={{ width: Math.max(10, ((phases.indexOf(state.phase.id) + 1) / phases.length) * 100) + '%' }} /></div>}
            {state.operation && state.steps.length > 1 && <ol className="progress-steps" aria-label="Startup steps">
              {state.steps.slice(-4).map((step, index) => <li key={index}>{step.message}</li>)}
            </ol>}
            <div className="operations-actions">{actions.map(([id, icon, label]) => <Button key={id} icon={icon} disabled={disabled} onClick={() => id === 'start' ? action(id) : setConfirmation([id, label])}>{label}</Button>)}</div>
          </section>
          <section><div className="section-bar fleet-title"><h2>Service health</h2><Button icon="logs" onClick={() => navigate('logs')}>Live Logs</Button></div>
            <div className="service-grid">{state.services.map(service => <ServiceCard key={service.id} service={service} />)}</div>
          </section>
        </>}
        {page === 'results' && <>
          <div className="page-heading"><div><h1>Final results</h1><p>{PUBLIC_DEPLOYMENT && result ? 'Historical evaluation · ' : ''}{result?.airflowRun ?? (resultError || 'Verified forecasts appear here after a successful run.')}</p></div>
            {result && <a className="button primary" href="/api/download" download><Icon name="download" />Download Results</a>}</div>
          {result && <>
            <Forecast result={result} onSku={selectSku} />
            {PUBLIC_DEPLOYMENT && <LiveForecast key={result.selected} sku={result.selected} />}
            <section className="panel metrics"><h2>Forecast performance</h2><table><thead><tr>{['Split', 'Rows', 'MAE', 'RMSE', 'MAPE', 'WAPE'].map(label => <th key={label}>{label}</th>)}</tr></thead>
              <tbody>{result.metrics.map(row => <tr key={row.split}><td>{row.split}</td><td>{Number(row.rows).toLocaleString()}</td><td>{Number(row.mae).toFixed(2)}</td><td>{Number(row.rmse).toFixed(2)}</td><td>{Number(row.mape).toFixed(2)}%</td><td>{Number(row.wape).toFixed(2)}%</td></tr>)}</tbody></table>
            </section>
            <details className="panel report"><summary>Verification report</summary><pre>{result.report}</pre></details>
          </>}
        </>}
        {page === 'logs' && <LogPanel logs={state.logs} />}
        {page === 'settings' && <section className="panel settings"><h1>Appearance</h1>
          <div><label htmlFor="theme">Theme</label><select id="theme" value={theme} onChange={event => setTheme(event.target.value)}><option value="system">System</option><option value="dark">Dark</option><option value="light">Light</option></select></div>
          <div><label htmlFor="brightness">Brightness</label><input id="brightness" type="range" min="70" max="120" value={brightness} onChange={event => setBrightness(Number(event.target.value))} /><output>{brightness}%</output></div>
          <div><span>Presentation mode</span><Button icon="full" onClick={toggleFull}>{full ? 'Exit fullscreen' : 'Enter fullscreen'}</Button></div>
        </section>}
      </div>
    </main>
    {confirmation && <div className="overlay" onClick={() => setConfirmation(null)}><section className="panel confirm" role="dialog" aria-modal="true" aria-label={confirmation[1]} onClick={event => event.stopPropagation()}>
      <h2>{confirmation[1]}</h2><p>{confirmation[0] === 'pipeline' ? 'Start a new Airflow run and train 100 SKU models?' : 'This temporarily takes the local dashboards offline.'}</p>
      <div><Button autoFocus onClick={() => setConfirmation(null)}>Cancel</Button><Button kind="primary" onClick={() => { action(confirmation[0]); setConfirmation(null); }}>Confirm</Button></div>
    </section></div>}
  </div>;
}

createRoot(document.getElementById('root')).render(<App />);
