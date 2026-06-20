let sentimentChart = null;
let aspectDoughnutChart = null;

function toggleTheme() {
    const body = document.body;
    const currentTheme = body.getAttribute('data-theme');
    const newTheme = currentTheme === 'dark' ? 'light' : 'dark';

    body.setAttribute('data-theme', newTheme);
    localStorage.setItem('skinalyze-theme', newTheme);
    updateThemeIcon(newTheme);

    safeDestroy(sentimentChart);
    safeDestroy(aspectDoughnutChart);
    sentimentChart = null;
    aspectDoughnutChart = null;

    renderChart();
}

function updateThemeIcon(theme) {
    const icon = document.getElementById('theme-icon');
    if (!icon) return;

    icon.className = theme === 'dark'
        ? 'fa-solid fa-sun'
        : 'fa-solid fa-moon';
}

function renderChart() {
    const ctx = document.getElementById('sentimentChart');
    const doughnutCtx = document.getElementById('aspectDoughnutChart');
    if (!ctx || !doughnutCtx) return;

    const dashboardData = window.skinalyzeDashboardData || {};
    const trend = dashboardData.sentiment_trend || {};
    const aspects = dashboardData.aspect_distribution || {};
    const isDark = document.body.getAttribute('data-theme') === 'dark';
    const primaryColor = isDark ? '#93C5FD' : '#1E3A8A';

    sentimentChart = new Chart(ctx, {
        type: 'bar',               // changed from 'line'
        data: {
            labels: trend.labels || [],
            datasets: [{
                label: 'Positive Sentiment (%)',
                data: trend.values || [],
                backgroundColor: isDark ? '#3B82F6' : '#1E3A8A',
                borderRadius: 6,
                borderWidth: 0
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
                y: {
                    min: 0, max: 100,
                    ticks: { color: isDark ? '#94A3B8' : '#6b7280' },
                    grid: { color: isDark ? '#1e293b' : '#f0f0f0' }
                },
                x: {
                    ticks: { color: isDark ? '#94A3B8' : '#6b7280' },
                    grid: { display: false }
                }
            }
        }
    });

    aspectDoughnutChart = new Chart(doughnutCtx, {
        type: 'doughnut',
        data: {
            labels: aspects.labels || [],
            datasets: [{
                data: aspects.values || [],
                backgroundColor: ['#3B82F6', '#60A5FA', '#1E3A8A', '#93C5FD'],
                borderWidth: 0,
                hoverOffset: 12
            }]
        },
        options: {
            maintainAspectRatio: false,
            cutout: '55%',
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: {
                        color: isDark ? '#94A3B8' : '#6b7280',
                        padding: 25,
                        font: { size: 13, family: 'Plus Jakarta Sans' }
                    }
                }
            }
        }
    });
}

async function analyzeSentiment() {
    const input = document.getElementById('analyzer-input');
    const text  = input ? input.value.trim() : '';

    // frontend validation
    if (!text) {
        showToast('Please enter a review before running analysis.', 'error');
        return;
    }
    if (text.split(/\s+/).length < 3) {
        showToast('Please enter at least 3 words for accurate analysis.', 'error');
        return;
    }

    const btn = document.getElementById('analyze-btn');
    btn.innerHTML = '<i class="fa-solid fa-spinner animate-spin"></i> Analyzing...';
    btn.disabled  = true;

    try {
        const response = await fetch('/analyze', {
            method:  'POST',
            headers: { 'Content-Type': 'application/json' },
            body:    JSON.stringify({ review: text })
        });

        const result = await response.json();

        if (!response.ok) {
            showToast(result.error || 'Analysis failed. Please try again.', 'error');  // ← was alert()
            return;
        }

        const setEl    = (id, val) => { const el = document.getElementById(id); if (el) el.innerText = val; };
        const setClass = (id, cls) => { const el = document.getElementById(id); if (el) el.className = cls; };

        setEl('aspects-count', Object.keys(result.aspects || {}).length);
        setEl('overall-sentiment', result.sentiment.toUpperCase());
        setEl('result-badge', result.sentiment.toUpperCase());
        setClass('result-badge', `px-3 py-1 rounded-full text-xs font-bold uppercase tracking-widest sentiment-${result.sentiment.toLowerCase()}`);
        setEl('result-text', `"${input.value}"`);

        renderAspectResults(result.aspects || {});
        document.getElementById('analyzer-result').classList.remove('hidden');

    } catch (error) {
        console.error('Error:', error);
        showToast('Something went wrong. Please try again.', 'error');  // ← was alert()
    } finally {
        btn.innerHTML = 'Run Analysis';
        btn.disabled  = false;
    }
}

function renderAspectResults(aspects) {
    const container = document.getElementById('aspects-container');
    container.innerHTML = '';

    for (const [aspect, sentiment] of Object.entries(aspects)) {
        const colors = sentimentColors(sentiment);
        const row = document.createElement('div');
        row.className = 'flex items-center justify-between px-4 py-3 rounded-xl animate-fade-in';
        row.style.background = 'var(--primary-bg)';
        row.innerHTML = `
            <div class="flex items-center gap-3">
                <div class="w-2 h-2 rounded-full" style="background: ${colors.text};"></div>
                <span class="font-semibold text-sm" style="color: var(--deep-blue);">
                    ${formatLabel(aspect)}
                </span>
            </div>
            <span class="px-3 py-1 rounded-full text-xs font-bold uppercase"
                  style="background: ${colors.bg}; color: ${colors.text};">
                ${sentiment}
            </span>
        `;
        container.appendChild(row);
    }
}

function sentimentColors(sentiment) {
    return {
        positive: { bg: '#D8F3DC', text: '#2D6A4F' },
        negative: { bg: '#FFD6D6', text: '#A4161A' },
        neutral: { bg: '#E5E5E5', text: '#5E5E5E' }
    }[sentiment] || { bg: '#E5E5E5', text: '#5E5E5E' };
}

function formatLabel(value) {
    return value.charAt(0).toUpperCase() + value.slice(1);
}

function clearAnalyzer() {
    document.getElementById('analyzer-input').value = '';
    document.getElementById('analyzer-result').classList.add('hidden');
}

function toggleMobileMenu() {
    const nav = document.getElementById('main-nav');
    nav.classList.toggle('hidden');
    nav.classList.toggle('flex');
    nav.classList.toggle('flex-col');
    nav.classList.toggle('absolute');
    nav.classList.toggle('top-20');
    nav.classList.toggle('mobile-nav');
    nav.classList.toggle('p-6');
    nav.classList.toggle('rounded-2xl');
    nav.classList.toggle('shadow-xl');
    nav.style.width = 'calc(100% - 2rem)';
}

function safeDestroy(chart) {
    if (chart && typeof chart.destroy === 'function') {
        chart.destroy();
    }
}

document.addEventListener('DOMContentLoaded', () => {
  const savedTheme = localStorage.getItem('skinalyze-theme') || document.documentElement.getAttribute('data-theme') || 'light';
  document.body.setAttribute('data-theme', savedTheme);
  updateThemeIcon(savedTheme);

  if (document.body.dataset.page === 'dashboard') {
    renderChart();
  }
});

// animated counters
document.querySelectorAll('.counter').forEach(counter => {
    const target = +counter.dataset.target;
    const suffix = counter.dataset.suffix || '';
    const step   = Math.ceil(target / 60);
    let current  = 0;
    const timer  = setInterval(() => {
        current = Math.min(current + step, target);
        counter.textContent = current + suffix;
        if (current >= target) clearInterval(timer);
    }, 20);
});

function setSample(text) {
    const input = document.getElementById('analyzer-input');
    input.value = text;
    input.focus();
}

function showToast(message, type = 'error') {
    const toast = document.getElementById('toast');
    if (!toast) return;
    toast.textContent = message;
    toast.className = type;
    void toast.offsetWidth;
    toast.classList.add('show');
    clearTimeout(toast._hideTimer);
    toast._hideTimer = setTimeout(() => toast.classList.remove('show'), 3000);
}