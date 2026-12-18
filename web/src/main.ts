import './ui/styles.css';
import { DashboardApp } from './ui/dashboard';

const root = document.getElementById('app');
if (!root) {
  throw new Error('Root element #app not found');
}

const app = new DashboardApp(root);
app.mount().catch((err) => {
  console.error('Failed to initialize Digital DNA Simulator:', err);
  root.innerHTML = `<div style="padding:24px;color:#fca5a5;font-family:monospace;">Initialization Error: ${String(err)}</div>`;
});
