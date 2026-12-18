import {
  Chart,
  LineController,
  LineElement,
  PointElement,
  LinearScale,
  CategoryScale,
  Tooltip,
  Legend,
  Filler
} from 'chart.js';
import type { TrialMetrics } from '../types';

Chart.register(
  LineController,
  LineElement,
  PointElement,
  LinearScale,
  CategoryScale,
  Tooltip,
  Legend,
  Filler
);

/**
 * Live Trial-by-Trial Convergence Chart (Task Error in cm & Mechanical Energy in Joules).
 */
export class TelemetryCharts {
  private chart: Chart;

  constructor(canvas: HTMLCanvasElement) {
    this.chart = new Chart(canvas, {
      type: 'line',
      data: {
        labels: [],
        datasets: [
          {
            label: 'Task Error (cm)',
            data: [],
            borderColor: '#38bdf8',
            backgroundColor: 'rgba(56, 189, 248, 0.14)',
            borderWidth: 2.2,
            pointRadius: 4,
            pointBackgroundColor: '#38bdf8',
            tension: 0.25,
            fill: true,
            yAxisID: 'yErr'
          },
          {
            label: 'Mech. Energy (J)',
            data: [],
            borderColor: '#f97316',
            backgroundColor: 'rgba(249, 115, 22, 0.08)',
            borderWidth: 2,
            borderDash: [5, 3],
            pointRadius: 3.5,
            pointBackgroundColor: '#f97316',
            tension: 0.25,
            fill: false,
            yAxisID: 'yEnergy'
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 180 },
        interaction: { mode: 'index', intersect: false },
        plugins: {
          legend: {
            labels: {
              color: '#cbd5e1',
              boxWidth: 12,
              font: { size: 11, family: 'Inter, system-ui, sans-serif' }
            }
          }
        },
        scales: {
          x: {
            ticks: { color: '#94a3b8', font: { size: 10 } },
            grid: { color: 'rgba(148, 163, 184, 0.1)' }
          },
          yErr: {
            type: 'linear',
            position: 'left',
            beginAtZero: true,
            title: { display: true, text: 'Error (cm)', color: '#38bdf8', font: { size: 10 } },
            ticks: { color: '#94a3b8', font: { size: 10 } },
            grid: { color: 'rgba(148, 163, 184, 0.1)' }
          },
          yEnergy: {
            type: 'linear',
            position: 'right',
            beginAtZero: true,
            title: { display: true, text: 'Energy (J)', color: '#f97316', font: { size: 10 } },
            ticks: { color: '#94a3b8', font: { size: 10 } },
            grid: { drawOnChartArea: false }
          }
        }
      }
    });
  }

  update(trials: TrialMetrics[]): void {
    this.chart.data.labels = trials.map((t) => `T${t.trialIndex}`);
    this.chart.data.datasets[0].data = trials.map((t) => t.taskErrorCm);
    this.chart.data.datasets[1].data = trials.map((t) => t.mechanicalEnergyJ);
    this.chart.update();
  }

  destroy(): void {
    this.chart.destroy();
  }
}
