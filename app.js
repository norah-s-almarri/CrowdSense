/* =========================================================
   APP.JS – Main JavaScript for Emotion Recognition System
   Handles: Auth, Charts, Navigation, Interactions
   ========================================================= */

"use strict";

// =========================================================
// UTILITIES
// =========================================================

function showToast(msg, type = 'info') {
  const t = document.getElementById('toast');
  if (!t) return;
  t.textContent = msg;
  t.className = `toast show ${type}`;
  setTimeout(() => { t.className = 'toast'; }, 3200);
}

function $(id) { return document.getElementById(id); }

// =========================================================
// PARTICLES (Left panel – auth pages)
// =========================================================

(function initParticles() {
  const panel = document.querySelector('.left-panel');
  if (!panel) return;

  // Create canvas
  const canvas = document.createElement('canvas');
  canvas.id = 'particleCanvas';
  canvas.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;pointer-events:none;z-index:1';
  panel.appendChild(canvas);

  const ctx = canvas.getContext('2d');
  let W, H, particles = [];

  function resize() {
    W = canvas.width  = panel.offsetWidth;
    H = canvas.height = panel.offsetHeight;
  }

  function randomBetween(a, b) { return a + Math.random() * (b - a); }

  function createParticle() {
    return {
      x: randomBetween(0, W),
      y: randomBetween(H * 0.45, H),
      r: randomBetween(0.8, 2.5),
      vx: randomBetween(-0.3, 0.3),
      vy: randomBetween(-0.6, -1.4),
      alpha: randomBetween(0.2, 0.9),
      decay: randomBetween(0.003, 0.008),
    };
  }

  function initParticles() {
    particles = [];
    for (let i = 0; i < 120; i++) particles.push(createParticle());
  }

  function draw() {
    ctx.clearRect(0, 0, W, H);
    particles.forEach((p, i) => {
      p.x += p.vx;
      p.y += p.vy;
      p.alpha -= p.decay;
      if (p.alpha <= 0 || p.y < H * 0.35) {
        particles[i] = createParticle();
        return;
      }
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(160, 80, 240, ${p.alpha})`;
      ctx.fill();
    });
    requestAnimationFrame(draw);
  }

  window.addEventListener('resize', () => { resize(); initParticles(); });
  resize();
  initParticles();
  draw();
})();



// كود المحاكاة الشامل للداشبورد (تنبيهات + ذكاء اصطناعي)
document.addEventListener("DOMContentLoaded", function() {
    
    // --- 1. محاكاة التنبيهات وتوحيد الأرقام ---
    const alertCounter = document.getElementById("alertCounter"); // رقم الكرت
    const topAlertCount = document.getElementById("alertCount"); // الرقم اللي فوق
    const bellBadge = document.querySelector(".bell-badge"); // النقطة الحمراء في الجرس
    
    if (alertCounter) {
        let currentAlerts = parseInt(alertCounter.innerText);
        
        // إخفاء النقطة الحمراء في البداية إذا العداد صفر
        if (bellBadge && currentAlerts === 0) {
            bellBadge.style.display = "none";
        }

        setInterval(() => {
            if (Math.random() > 0.7) {
                currentAlerts++; // زيادة التنبيهات
                
                // تحديث الأرقام في الشاشة
                alertCounter.innerText = currentAlerts;
                if (topAlertCount) topAlertCount.innerText = currentAlerts;
                
                // إظهار النقطة الحمراء لأن صار فيه تنبيه جديد
                if (bellBadge) bellBadge.style.display = "block";
                
                // حركة الوميض للفت الانتباه
                alertCounter.style.opacity = '0.3';
                setTimeout(() => alertCounter.style.opacity = '1', 300);
            }
        }, 8000); 
    }

    // --- 2. محاكاة نسبة الذكاء الاصطناعي (AI Confidence) ---
    // بنسحب الرقم من الكرت الثالث (نفترض إنك بتعطينه id عشان نوصله)
    const aiConfidenceLabel = document.querySelector(".stats-grid .card:nth-child(3) div:nth-child(2) div:nth-child(2)");
    
    if (aiConfidenceLabel) {
        setInterval(() => {
            // توليد رقم عشوائي بين 91 و 98
            const newConfidence = Math.floor(Math.random() * (98 - 91 + 1)) + 91;
            aiConfidenceLabel.innerText = newConfidence + "%";
            
            // تغيير لون الرقم شوي بين البنفسجي الفاتح والغامق للواقعية
            aiConfidenceLabel.style.color = newConfidence > 95 ? "#a855f7" : "#9333ea";
        }, 5000); // يتحدث كل 5 ثواني
    }
});
// =========================================================
// SIGN IN
// =========================================================

async function handleSignIn() {
  const email = $('signin-email');
  const pw    = $('signin-password');
  if (!email || !pw) return;

  const btn = document.getElementById('signinBtn');
  if (!email.value.trim()) {
    email.classList.add('shake');
    showToast('Please enter your email', 'error');
    setTimeout(() => email.classList.remove('shake'), 500);
    return;
  }
  if (!pw.value) {
    pw.classList.add('shake');
    showToast('Please enter your password', 'error');
    setTimeout(() => pw.classList.remove('shake'), 500);
    return;
  }

  btn.textContent = 'SIGNING IN...';
  btn.disabled = true;

  try {
    const response = await fetch("http://127.0.0.1:8000/signin", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email: email.value, password: pw.value })
    });

    const result = await response.json();

    if (response.ok) {
      sessionStorage.setItem('loggedIn', 'true');
      sessionStorage.setItem('userEmail', result.email);
      sessionStorage.setItem('userName', result.name);
      
      // 👇 هذا هو السطر الجديد اللي بيحفظ وقت الدخول الفعلي
      localStorage.setItem('lastLoginTime', new Date().toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit', hour12: true }));
      
      showToast('Welcome back, ' + result.name + '!', 'success');
      setTimeout(() => { window.location.href = 'index.html'; }, 600);
    } else {
      showToast(result.detail, 'error');
      btn.textContent = 'SIGN IN';
      btn.disabled = false;
      
      if (result.detail === "Please verify your email first!") {
          sessionStorage.setItem('userEmail', email.value);
          setTimeout(() => { window.location.href = 'verification.html'; }, 1500);
      }
    }
  } catch (error) {
    showToast('Server error. Please try again.', 'error');
    btn.textContent = 'SIGN IN';
    btn.disabled = false;
  }
}

// Password toggle
(function initPwToggle() {
  const btn   = $('togglePw');
  const input = $('signin-password');
  if (!btn || !input) return;
  btn.addEventListener('click', () => {
    const show = input.type === 'password';
    input.type = show ? 'text' : 'password';
    btn.querySelector('svg').style.opacity = show ? '0.6' : '1';
  });
})();

// Input field shake animation on keypress enter
(function initSigninEnter() {
  const inputs = document.querySelectorAll('.field-input');
  inputs.forEach(el => {
    el.addEventListener('keydown', e => {
      if (e.key === 'Enter') handleSignIn();
    });
  });
})();


// =========================================================
// SIGN UP
// =========================================================

async function handleSignUp() {
  const name    = $('signup-name');
  const email   = $('signup-email');
  const pw      = $('signup-password');
  const confPw  = $('signup-confirm-password');
  
  if (!name || !email || !pw || !confPw) return;

  if (!name.value.trim()) {
    showToast('Please enter your name', 'error');
    name.focus(); return;
  }
  if (!email.value.trim() || !email.value.includes('@')) {
    showToast('Please enter a valid email', 'error');
    email.focus(); return;
  }
  if (pw.value.length < 6) {
    showToast('Password must be at least 6 characters', 'error');
    pw.focus(); return;
  }
  if (pw.value !== confPw.value) {
    showToast('Passwords do not match!', 'error');
    confPw.classList.add('shake');
    setTimeout(() => confPw.classList.remove('shake'), 500);
    confPw.focus();
    return;
  }

  const btn = document.querySelector('.btn-primary');
  if (btn) { 
    btn.textContent = 'CREATING ACCOUNT...'; 
    btn.disabled = true; 
  }

  try {
    const response = await fetch("http://127.0.0.1:8000/signup", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: name.value,
        email: email.value,
        password: pw.value
      })
    });

    const result = await response.json();

    if (response.ok) {
      sessionStorage.setItem('userEmail', email.value);
      sessionStorage.setItem('userName', name.value);
      showToast('Account created successfully!', 'success');
      setTimeout(() => { window.location.href = 'verification.html'; }, 800);
    } else {
      showToast(result.detail, 'error');
      if (btn) { btn.textContent = 'SIGN UP'; btn.disabled = false; }
    }
  } catch (error) {
    showToast('Server error. Please try again.', 'error');
    if (btn) { btn.textContent = 'SIGN UP'; btn.disabled = false; }
  }
}

(function initPwStrength() {
  const pw  = $('signup-password');
  const bar = $('pwStrength');
  const fill = $('pwFill');
  const label = $('pwLabel');
  if (!pw || !bar) return;

  const toggle = $('togglePwSignup');
  if (toggle) {
    toggle.addEventListener('click', () => {
      const show = pw.type === 'password';
      pw.type = show ? 'text' : 'password';
    });
  }

  pw.addEventListener('input', () => {
    const val = pw.value;
    if (!val) { bar.style.display = 'none'; return; }
    bar.style.display = 'block';

    let score = 0;
    if (val.length >= 8) score++;
    if (/[A-Z]/.test(val)) score++;
    if (/[0-9]/.test(val)) score++;
    if (/[^A-Za-z0-9]/.test(val)) score++;

    const pct   = ['25%', '50%', '75%', '100%'][score - 1] || '15%';
    const col   = ['#ef4444', '#eab308', '#3b82f6', '#22c55e'][score - 1] || '#ef4444';
    const lbl   = ['Weak', 'Fair', 'Good', 'Strong'][score - 1] || 'Too short';
    fill.style.width = pct; fill.style.background = col;
    label.textContent = lbl; label.style.color = col;
  });
})();

(function initConfirmPwToggle() {
    const toggleConfirmBtn = document.getElementById('toggleConfirmPw');
    const confirmInput = document.getElementById('signup-confirm-password');

    if(toggleConfirmBtn && confirmInput) {
        toggleConfirmBtn.addEventListener('click', function() {
            const type = confirmInput.getAttribute('type') === 'password' ? 'text' : 'password';
            confirmInput.setAttribute('type', type);
            const svg = this.querySelector('svg');
            if(svg) svg.style.opacity = (type === 'text') ? '0.6' : '1';
        });
    }
})();

// =========================================================
// VERIFICATION / OTP
// =========================================================

(function initOTP() {
  const boxes = document.querySelectorAll('.otp-box');
  if (!boxes.length) return;

  boxes.forEach((box, i) => {
    box.addEventListener('input', e => {
      const val = e.target.value.replace(/\D/g, '');
      e.target.value = val;
      if (val && boxes[i + 1]) boxes[i + 1].focus();
      if (val) e.target.classList.add('filled');
      else e.target.classList.remove('filled');
    });

    box.addEventListener('keydown', e => {
      if (e.key === 'Backspace' && !box.value && boxes[i - 1]) {
        boxes[i - 1].focus();
        boxes[i - 1].value = '';
        boxes[i - 1].classList.remove('filled');
      }
      if (e.key === 'Enter') handleVerify();
    });

    box.addEventListener('paste', e => {
      e.preventDefault();
      const data = e.clipboardData.getData('text').replace(/\D/g, '').slice(0, 5);
      [...data].forEach((ch, j) => {
        if (boxes[j]) { boxes[j].value = ch; boxes[j].classList.add('filled'); }
      });
      if (boxes[data.length]) boxes[data.length].focus();
    });
  });
})();

async function handleVerify() {
  const boxes = document.querySelectorAll('.otp-box');
  const code  = [...boxes].map(b => b.value).join('');

  if (code.length < 5) {
    boxes.forEach(b => { b.classList.add('shake'); setTimeout(() => b.classList.remove('shake'), 500); });
    showToast('Please enter all 5 digits', 'error');
    return;
  }

  const btn = document.querySelector('.btn-primary');
  if (btn) { btn.textContent = 'Verifying...'; btn.disabled = true; }

  const email = sessionStorage.getItem('userEmail');
  if (!email) {
      showToast('Session expired. Please sign up again.', 'error');
      if (btn) { btn.textContent = 'Verify'; btn.disabled = false; }
      return;
  }

  try {
    const response = await fetch("http://127.0.0.1:8000/verify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email: email, otp: code })
    });

    const result = await response.json();

    if (response.ok) {
      sessionStorage.setItem('verified', 'true');
      showToast('Email verified successfully!', 'success');
      setTimeout(() => { window.location.href = 'index.html'; }, 700);
    } else {
      showToast(result.detail, 'error');
      boxes.forEach(b => b.value = ''); 
      if (boxes[0]) boxes[0].focus();
      if (btn) { btn.textContent = 'Verify'; btn.disabled = false; }
    }
  } catch (error) {
    showToast('Server error. Please try again.', 'error');
    if (btn) { btn.textContent = 'Verify'; btn.disabled = false; }
  }
}

let resendTimer = null;

function handleResend(e) {
  e.preventDefault();
  const link  = $('resendLink');
  const cd    = $('countdown');
  const timer = $('timer');
  if (!link || !cd) return;

  link.style.display = 'none';
  cd.style.display = 'block';
  let seconds = 60;
  timer.textContent = seconds;

  resendTimer = setInterval(() => {
    seconds--;
    timer.textContent = seconds;
    if (seconds <= 0) {
      clearInterval(resendTimer);
      cd.style.display = 'none';
      link.style.display = 'inline';
      showToast('Verification code resent!', 'success');
    }
  }, 1000);
}

// =========================================================
// LOGOUT
// =========================================================

function handleLogout() {
  if (confirm('Are you sure you want to logout?')) {
    sessionStorage.clear();
    showToast('Logged out successfully', 'success');
    setTimeout(() => { window.location.href = 'signin.html'; }, 700);
  }
}

// =========================================================
// CHART HELPERS (SVG-based, no external deps)
// =========================================================

// Generate a smooth sine-wave-like data path
function generateCurveData(points, seed, amp, offset) {
  return Array.from({length: points}, (_, i) => {
    const t = i / (points - 1);
    return offset + amp * (
      0.5 * Math.sin(t * 6 + seed) +
      0.3 * Math.sin(t * 12 + seed * 2) +
      0.2 * Math.cos(t * 4 + seed * 0.5)
    );
  });
}

function smoothPath(points, xScale, yScale, H) {
  if (!points.length) return '';
  let d = `M ${0} ${H - points[0] * H}`;
  for (let i = 1; i < points.length; i++) {
    const x0 = (i - 1) * xScale;
    const y0 = H - points[i - 1] * H;
    const x1 = i * xScale;
    const y1 = H - points[i] * H;
    const cpx = (x0 + x1) / 2;
    d += ` C ${cpx} ${y0} ${cpx} ${y1} ${x1} ${y1}`;
  }
  return d;
}

// Draw line chart on a <canvas>
function drawLineChart(canvasId, datasets) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;

  const ctx = canvas.getContext('2d');
  const W = canvas.width  = canvas.parentElement.offsetWidth  || 600;
  const H = canvas.height = canvas.parentElement.offsetHeight || 180;

  ctx.clearRect(0, 0, W, H);

  // Grid lines
  ctx.strokeStyle = 'rgba(255,255,255,0.05)';
  ctx.lineWidth = 1;
  for (let i = 0; i <= 5; i++) {
    const y = (H / 5) * i;
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
  }

  const points = 12;
  const xScale = W / (points - 1);

  datasets.forEach(ds => {
    const data = generateCurveData(points, ds.seed, ds.amp, ds.base);

    // Gradient fill
    const grad = ctx.createLinearGradient(0, 0, 0, H);
    grad.addColorStop(0, ds.color.replace(')', ',0.15)').replace('rgb', 'rgba'));
    grad.addColorStop(1, ds.color.replace(')', ',0)').replace('rgb', 'rgba'));

    // Fill path
    ctx.beginPath();
    ctx.moveTo(0, H);
    data.forEach((v, i) => {
      const x = i * xScale;
      const y = H - Math.max(0, Math.min(1, v)) * (H - 10) - 5;
      if (i === 0) ctx.lineTo(x, y);
      else {
        const px = (i - 1) * xScale;
        const py = H - Math.max(0, Math.min(1, data[i-1])) * (H - 10) - 5;
        const cpx = (px + x) / 2;
        ctx.bezierCurveTo(cpx, py, cpx, y, x, y);
      }
    });
    ctx.lineTo((points - 1) * xScale, H);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    // Stroke path
    ctx.beginPath();
    data.forEach((v, i) => {
      const x = i * xScale;
      const y = H - Math.max(0, Math.min(1, v)) * (H - 10) - 5;
      if (i === 0) ctx.moveTo(x, y);
      else {
        const px = (i - 1) * xScale;
        const py = H - Math.max(0, Math.min(1, data[i-1])) * (H - 10) - 5;
        const cpx = (px + x) / 2;
        ctx.bezierCurveTo(cpx, py, cpx, y, x, y);
      }
    });
    ctx.strokeStyle = ds.color;
    ctx.lineWidth = 2.5;
    ctx.stroke();
  });
}

// Draw donut chart on <canvas>
function drawDonut(canvasId, slices) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width  = 180;
  const H = canvas.height = 180;
  const cx = W / 2, cy = H / 2, r = 72, thickness = 22;

  ctx.clearRect(0, 0, W, H);

  let start = -Math.PI / 2;
  slices.forEach(s => {
    const end = start + (s.pct / 100) * Math.PI * 2;
    ctx.beginPath();
    ctx.arc(cx, cy, r, start, end);
    ctx.arc(cx, cy, r - thickness, end, start, true);
    ctx.closePath();
    ctx.fillStyle = s.color;
    ctx.fill();
    start = end;
  });

  // Center hole
  ctx.beginPath();
  ctx.arc(cx, cy, r - thickness - 2, 0, Math.PI * 2);
  ctx.fillStyle = '#0c1530';
  ctx.fill();
}

// Bar chart animation
function animateBars() {
  const bars = document.querySelectorAll('.bar-fill');
  bars.forEach(bar => {
    const target = bar.style.height;
    bar.style.height = '0';
    setTimeout(() => { bar.style.height = target; }, 100);
  });
}

// =========================================================
// DASHBOARD
// =========================================================

// =========================================================
// DASHBOARD (Updated with Chart.js)
// =========================================================

(function initDashboard() {
    // التأكد من وجود العناصر قبل رسم المخططات
    const barCanvas = document.getElementById('emotionBarChart');
    const lineCanvas = document.getElementById('temporalChart');
    if (!barCanvas && !lineCanvas) return;

    // إعدادات عامة لتناسب التصميم الداكن
    Chart.defaults.color = '#7a8bac'; 
    Chart.defaults.font.family = "'Exo 2', sans-serif"; 

    // 1. المخطط العمودي (Emotion Class)
    if (barCanvas) {
        new Chart(barCanvas.getContext('2d'), {
            type: 'bar',
            data: {
                labels: ['Positive', 'Neutral', 'Negative'],
                datasets: [{
                    data: [0.70, 0.52, 0.36], 
                    backgroundColor: ['#22c55e', '#eab308', '#ef4444'],
                    borderRadius: 6,
                    barThickness: 45
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    y: { beginAtZero: true, max: 1.0, grid: { color: 'rgba(255,255,255,0.05)' } },
                    x: { grid: { display: false } }
                }
            }
        });
    }

    // 2. المخطط الخطي المتعرج (Temporal Trends)
    if (lineCanvas) {
        new Chart(lineCanvas.getContext('2d'), {
            type: 'line',
            data: {
                labels: ['10:00', '10:20', '10:40', '11:00', '11:20', '11:40', '12:00', '12:20', '12:40', '01:00'],
                datasets: [
                    { label: 'Positive', data: [0.1, 0.4, 0.3, 0.6, 0.5, 0.3, 0.7, 0.4, 0.2, 0.8], borderColor: '#22c55e', tension: 0.4, borderWidth: 2, pointRadius: 0 },
                    { label: 'Neutral', data: [0.4, 0.2, 0.1, 0.1, 0.2, 0.3, 0.2, 0.2, 0.5, 0.6], borderColor: '#eab308', tension: 0.4, borderWidth: 2, pointRadius: 0 },
                    { label: 'Negative', data: [0.6, 0.1, 0.05, 0.2, 0.45, 0.1, 0.05, 0.1, 0.15, 0.3], borderColor: '#ef4444', tension: 0.4, borderWidth: 2, pointRadius: 0 }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    y: { beginAtZero: true, max: 1.0, grid: { color: 'rgba(255,255,255,0.05)' } },
                    x: { grid: { color: 'rgba(255,255,255,0.05)' } }
                }
            }
        });
    }
})();

function selectCamera(btn, camName) {
  document.querySelectorAll('.cam-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  const el = document.getElementById('selectedCam');
  if (el) el.textContent = camName;
  showToast(`Switched to ${camName}`, 'success');
}

function inputChange(radio) {
  const mode = radio.value;
  showToast(mode === 'realtime' ? 'Real-time stream selected' : 'Upload video mode selected', 'info');
}

// =========================================================
// LIVE ANALYSIS
// =========================================================

(function initLiveAnalysis() {
  if (!document.getElementById('liveTimelineChart')) return;

  // Timeline
  drawLineChart('liveTimelineChart', [
    { color: 'rgb(34,197,94)',  seed: 1.1, amp: 0.3, base: 0.5 },
    { color: 'rgb(234,179,8)', seed: 2.7, amp: 0.2, base: 0.38 },
    { color: 'rgb(239,68,68)', seed: 3.9, amp: 0.2, base: 0.28 },
  ]);

  // Donut
  drawDonut('donutChart', [
    { pct: 65, color: '#22c55e' },
    { pct: 22, color: '#eab308' },
    { pct: 13, color: '#ef4444' },
  ]);

  // Animate detected count
  animateCount('detectedCount', 0, 28, 1200);
})();

function animateCount(id, from, to, duration) {
  const el = document.getElementById(id);
  if (!el) return;
  const start = performance.now();
  function step(now) {
    const p = Math.min((now - start) / duration, 1);
    el.textContent = Math.round(from + (to - from) * p);
    if (p < 1) requestAnimationFrame(step);
  }
  requestAnimationFrame(step);
}

function setTimeRange(btn, range) {
  document.querySelectorAll('.time-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  // Redraw with slight variation
  drawLineChart('liveTimelineChart', [
    { color: 'rgb(34,197,94)',  seed: parseFloat(range) * 0.3, amp: 0.3, base: 0.5 },
    { color: 'rgb(234,179,8)', seed: parseFloat(range) * 0.6, amp: 0.2, base: 0.38 },
    { color: 'rgb(239,68,68)', seed: parseFloat(range) * 0.9, amp: 0.2, base: 0.28 },
  ]);
  showToast(`Showing last ${range} minutes`, 'info');
}

function changeFps(val) {
  const el = document.getElementById('currentFps');
  if (el) el.textContent = val;
  showToast(`FPS set to ${val}`, 'info');
}

// =========================================================
// RECORDED ANALYSIS
// =========================================================

(function initRecordedAnalysis() {
  if (!document.getElementById('recChart')) return;

  drawLineChart('recChart', [
    { color: 'rgb(34,197,94)',  seed: 0.9, amp: 0.3, base: 0.5 },
    { color: 'rgb(234,179,8)', seed: 2.2, amp: 0.2, base: 0.38 },
    { color: 'rgb(239,68,68)', seed: 3.5, amp: 0.2, base: 0.28 },
  ]);
})();

function selectSession(row) {
  document.querySelectorAll('.sess-row').forEach(r => r.classList.remove('selected'));
  row.classList.add('selected');
  const name = row.cells[0].textContent;
  showToast(`Selected session: ${name}`, 'info');
  // Redraw chart with variation
  const seed = Math.random() * 5;
  drawLineChart('recChart', [
    { color: 'rgb(34,197,94)',  seed: seed, amp: 0.3, base: 0.5 },
    { color: 'rgb(234,179,8)', seed: seed+1.3, amp: 0.2, base: 0.38 },
    { color: 'rgb(239,68,68)', seed: seed+2.6, amp: 0.2, base: 0.28 },
  ]);
}

function switchChartTab(btn, tab) {
  document.querySelectorAll('.chart-tab').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  const seed = tab === 'summary' ? 1 : 3;
  drawLineChart('recChart', [
    { color: 'rgb(34,197,94)',  seed, amp: 0.3, base: 0.5 },
    { color: 'rgb(234,179,8)', seed: seed+1, amp: 0.2, base: 0.38 },
    { color: 'rgb(239,68,68)', seed: seed+2, amp: 0.2, base: 0.28 },
  ]);
}

function triggerUpload() {
  const inp = document.getElementById('videoUpload');
  if (inp) inp.click();
}

async function handleUpload(inp) {
  const file = inp.files[0];
  if (!file) return;

  showToast(`Uploading and analyzing: ${file.name}`, 'info');

  const formData = new FormData();
  formData.append("video", file);

  try {
    const response = await fetch("http://127.0.0.1:8000/api/analyze-video", {
      method: "POST",
      body: formData
    });

    const result = await response.json();
    console.log("Recorded analysis result:", result);
    
    // ===== Show result card on the page =====
const resultCard = document.getElementById("analysisResultCard");

if (resultCard) {
  resultCard.style.display = "block";

  document.getElementById("resVideo").textContent = result.filename || file.name;
  document.getElementById("resEmotion").textContent = result.dominant_emotion || "-";

  const emotionEl = document.getElementById("resEmotion");

if (emotionEl) {
  emotionEl.classList.remove("emotion-positive", "emotion-neutral", "emotion-negative");

  const emotion = (result.dominant_emotion || "").toLowerCase();

  if (emotion === "positive") {
    emotionEl.classList.add("emotion-positive");
  } else if (emotion === "neutral") {
    emotionEl.classList.add("emotion-neutral");
  } else if (emotion === "negative") {
    emotionEl.classList.add("emotion-negative");
  }
}

  const resultProbs = result.emotion_probabilities || {};

  document.getElementById("resPositive").textContent =
    `${Math.round((resultProbs.Positive ?? resultProbs.positive ?? 0) * 100)}%`;

  document.getElementById("resNeutral").textContent =
    `${Math.round((resultProbs.Neutral ?? resultProbs.neutral ?? 0) * 100)}%`;

  document.getElementById("resNegative").textContent =
    `${Math.round((resultProbs.Negative ?? resultProbs.negative ?? 0) * 100)}%`;

  document.getElementById("resStatus").textContent = result.status || "-";
}
    if (result.status !== "success") {
      showToast(result.message || "Analysis failed", "error");
      return;
    }

    const probs = result.emotion_probabilities || {};
    const positive = probs.Positive ?? probs.positive ?? 0;
    const neutral = probs.Neutral ?? probs.neutral ?? 0;
    const negative = probs.Negative ?? probs.negative ?? 0;

    window.lastRecordedResult = { positive, neutral, negative };
    localStorage.setItem("lastAnalysisResult", JSON.stringify({
  filename: result.filename || file.name,
  dominant_emotion: result.dominant_emotion || "-",
  positive: positive,
  neutral: neutral,
  negative: negative,
  status: result.status || "-",
  analyzed_at: new Date().toLocaleString()
}));
    // Add uploaded video as a new session row
    const tbody = document.getElementById('sessionsBody');
    if (tbody) {
      const tr = document.createElement('tr');
      tr.className = 'sess-row selected';
      tr.setAttribute('onclick', 'selectSession(this)');

      document.querySelectorAll('.sess-row').forEach(r => r.classList.remove('selected'));

      const today = new Date().toLocaleDateString('en-GB');
      const videoURL = URL.createObjectURL(file);
const video = document.createElement("video");

video.preload = "metadata";
video.src = videoURL;

video.onloadedmetadata = () => {
  URL.revokeObjectURL(videoURL);

  const totalSeconds = Math.round(video.duration);
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;

  const durationText =
    minutes > 0 ? `${minutes} min ${seconds} sec` : `${seconds} sec`;

  tr.innerHTML = `
    <td>${file.name.replace(/\.[^.]+$/, '')}</td>
    <td>${today}</td>
    <td>${durationText}</td>
    <td><span class="resource-tag uploaded">${result.dominant_emotion}</span></td>
  `;

  
};
      tbody.insertBefore(tr, tbody.firstChild);
    }

    // Update chart with real model result
    drawRecordedResultChart(positive, neutral, negative);

    // Update peak cards with model result
    updatePeakCards(result.dominant_emotion, positive, neutral, negative);

    showToast(`Analysis completed: ${result.dominant_emotion}`, 'success');

  } catch (error) {
    console.error("Upload error:", error);
    showToast("Upload failed. Check backend terminal.", "error");
  }
}

function drawRecordedResultChart(positive, neutral, negative) {
  const canvas = document.getElementById('recChart');
  if (!canvas) return;

  const ctx = canvas.getContext('2d');
  const W = canvas.width = canvas.parentElement.offsetWidth || 600;
  const H = canvas.height = canvas.parentElement.offsetHeight || 200;

  ctx.clearRect(0, 0, W, H);

  const labels = ['Positive', 'Neutral', 'Negative'];
  const values = [positive, neutral, negative];
  const colors = ['#22c55e', '#eab308', '#ef4444'];

  const maxValue = 1;
  const barWidth = W / 6;
  const gap = W / 8;

  values.forEach((value, i) => {
    const x = gap + i * (barWidth + gap);
    const barHeight = Math.max(5, (value / maxValue) * (H - 40));
    const y = H - barHeight - 25;

    ctx.fillStyle = colors[i];
    ctx.fillRect(x, y, barWidth, barHeight);

    ctx.fillStyle = '#ffffff';
    ctx.font = '13px Arial';
    ctx.textAlign = 'center';
    ctx.fillText(`${Math.round(value * 100)}%`, x + barWidth / 2, y - 8);

    ctx.fillStyle = '#9ca3af';
    ctx.font = '12px Arial';
    ctx.fillText(labels[i], x + barWidth / 2, H - 5);
  });
}

function updatePeakCards(dominantEmotion, positive, neutral, negative) {
  const peakTypes = document.querySelectorAll('.peak-type');
  const peakDescs = document.querySelectorAll('.peak-desc');
  const peakTimes = document.querySelectorAll('.peak-time');

  if (peakTypes[0]) peakTypes[0].textContent = 'Dominant Emotion';
  if (peakDescs[0]) peakDescs[0].textContent = dominantEmotion || '-';
  if (peakTimes[0]) peakTimes[0].textContent = new Date().toLocaleTimeString();

  if (peakTypes[1]) peakTypes[1].textContent = 'Probabilities';
  if (peakDescs[1]) {
    peakDescs[1].textContent =
      `Positive: ${Math.round(positive * 100)}%, Neutral: ${Math.round(neutral * 100)}%, Negative: ${Math.round(negative * 100)}%`;
  }
  if (peakTimes[1]) peakTimes[1].textContent = 'Real model result';
}

function downloadReport() {
  showToast('Preparing report for download...', 'info');
  setTimeout(() => {
    // Create a simple text report
    const content = `Emotion Recognition System – Session Report\n${'='.repeat(50)}\nGenerated: ${new Date().toLocaleString()}\n\nSessions: Concert Event, Train Station, Public Festival, Sporting Event\nDominant Emotion: Positive (65%)\nTotal Detected: 28\n`;
    const blob = new Blob([content], {type: 'text/plain'});
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'session_report.txt';
    a.click();
    showToast('Report downloaded!', 'success');
  }, 800);
}

// =========================================================
// ALERTS
// =========================================================

function viewAlertDetails(btn) {
  const card  = btn.closest('.alert-card');
  const name  = card.querySelector('.alert-name').textContent;
  const detail= card.querySelector('.alert-detail').textContent;
  const time  = card.querySelector('.alert-time-text').textContent;
  const date  = card.querySelector('.alert-date-text').textContent;

  const modal = $('alertModal');
  const title = $('modalTitle');
  const body  = $('modalBody');
  if (!modal || !title || !body) return;

  title.textContent = name;
  body.innerHTML = `
    <div class="detail-row"><span class="detail-key">Alert:</span><span>${name}</span></div>
    <div class="detail-row"><span class="detail-key">Description:</span><span>${detail}</span></div>
    <div class="detail-row"><span class="detail-key">Time:</span><span>${time}</span></div>
    <div class="detail-row"><span class="detail-key">Date:</span><span>${date}</span></div>
    <div class="detail-row"><span class="detail-key">Status:</span><span style="color:#eab308">Unresolved</span></div>
  `;
  modal.classList.add('open');
}

function closeAlertModal() {
  const modal = $('alertModal');
  if (modal) modal.classList.remove('open');
}

function closeModal(e) {
  if (e.target === e.currentTarget) e.currentTarget.classList.remove('open');
}

function filterAlerts() {
  const type   = ($('alertTypeFilter') || {}).value || '';
  const cards  = document.querySelectorAll('.alert-card');
  cards.forEach(card => {
    const cardType = card.dataset.type || '';
    if (!type || cardType === type) {
      card.style.display = '';
    } else {
      card.style.display = 'none';
    }
  });
}

function loadMoreAlerts(e) {
  e.preventDefault();
  const list = document.getElementById('alertsList');
  if (!list) return;

  const moreAlerts = [
    { type: 'warning', color: 'yellow', title: 'Camera 04 Latency', detail: 'High latency detected on Camera 04', time: '3:45 PM', date: '30/03/2026' },
    { type: 'danger',  color: 'red',    title: 'Crowd Density Alert', detail: 'High crowd density near Exit B', time: '9:00 AM', date: '29/03/2026' },
  ];

  moreAlerts.forEach(a => {
    const div = document.createElement('div');
    div.className = `alert-card ${a.type}`;
    div.dataset.type = a.type;
    div.innerHTML = `
      <div class="alert-icon-wrap ${a.color}">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" width="22" height="22">
          <path d="M10.29 3.86L1.82 18a2 2 0 001.71 3h16.94a2 2 0 001.71-3L13.71 3.86a2 2 0 00-3.42 0z"/>
          <line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>
        </svg>
      </div>
      <div class="alert-content">
        <h3 class="alert-name">${a.title}</h3>
        <p class="alert-detail">${a.detail}</p>
      </div>
      <div class="alert-meta">
        <div class="alert-datetime">
          <span class="alert-time-text">${a.time}</span>
          <span class="alert-date-text">${a.date}</span>
        </div>
        <button class="view-details-btn" onclick="viewAlertDetails(this)">view Details</button>
      </div>
    `;
    list.appendChild(div);
  });

  showToast('Loaded more alerts', 'info');
}

// =========================================================
// ACCOUNT SETTINGS
// =========================================================

function switchTab(btn, panelId) {
  document.querySelectorAll('.settings-tab').forEach(t => t.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.settings-panel').forEach(p => p.classList.remove('active'));
  const panel = document.getElementById(`panel-${panelId}`);
  if (panel) panel.classList.add('active');
}

let editingPersonal = false;

function toggleEditPersonal() {
  editingPersonal = !editingPersonal;
  const inputs = ['firstName', 'lastName', 'emailAddr', 'phone'];
  const saveRow = $('savePersonalRow');
  const editBtn = $('editPersonalBtn');

  inputs.forEach(id => {
    const inp = $(id);
    if (!inp) return;
    inp.readOnly = !editingPersonal;
    if (editingPersonal) inp.removeAttribute('readonly');
    else inp.setAttribute('readonly', '');
  });

  if (saveRow) saveRow.style.display = editingPersonal ? 'flex' : 'none';
  if (editBtn) editBtn.querySelector('svg').style.opacity = editingPersonal ? '0.4' : '1';
}

function savePersonalInfo() {
  const firstName = $('firstName');
  const lastName  = $('lastName');
  if (!firstName || !lastName) return;
  if (!firstName.value.trim()) { showToast('First name is required', 'error'); return; }

  // Save to session
  sessionStorage.setItem('firstName', firstName.value);
  sessionStorage.setItem('lastName', lastName.value);

  // Lock fields
  editingPersonal = false;
  ['firstName','lastName','emailAddr','phone'].forEach(id => {
    const inp = $(id);
    if (inp) inp.setAttribute('readonly', '');
  });
  const saveRow = $('savePersonalRow');
  if (saveRow) saveRow.style.display = 'none';
  showToast('Profile updated successfully!', 'success');
}

function cancelEditPersonal() {
  editingPersonal = false;
  ['firstName','lastName','emailAddr','phone'].forEach(id => {
    const inp = $(id);
    if (inp) inp.setAttribute('readonly', '');
  });
  const saveRow = $('savePersonalRow');
  if (saveRow) saveRow.style.display = 'none';
}

function editProfile() {
  showToast('Profile picture upload coming soon', 'info');
}

function togglePwField(id, btn) {
  const inp = $(id);
  if (!inp) return;
  const show = inp.type === 'password';
  inp.type = show ? 'text' : 'password';
  btn.style.opacity = show ? '0.5' : '1';
}

function updatePassword() {
  const cur  = ($('currentPw') || {}).value;
  const nw   = ($('newPw')     || {}).value;
  const conf = ($('confirmPw') || {}).value;

  if (!cur)  { showToast('Enter current password', 'error'); return; }
  if (!nw || nw.length < 6) { showToast('New password must be at least 6 chars', 'error'); return; }
  if (nw !== conf) { showToast('Passwords do not match', 'error'); return; }

  const btn = document.querySelector('.update-pw-btn');
  if (btn) { btn.textContent = 'Updating...'; btn.disabled = true; }

  setTimeout(() => {
    showToast('Password updated successfully!', 'success');
    if (btn) { btn.textContent = 'Update Password'; btn.disabled = false; }
    ['currentPw','newPw','confirmPw'].forEach(id => { const inp = $(id); if (inp) inp.value = ''; });
  }, 1000);
}

function confirmDeleteAccount() {
  const modal = $('deleteModal');
  if (modal) modal.classList.add('open');
}

function closeDeleteModal() {
  const modal = $('deleteModal');
  if (modal) modal.classList.remove('open');
}

function deleteAccount() {
  showToast('Account deletion requested. Redirecting...', 'error');
  setTimeout(() => {
    sessionStorage.clear();
    window.location.href = 'signin.html';
  }, 1500);
}

function setTheme(btn, theme) {
  document.querySelectorAll('.theme-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  showToast(`${theme.charAt(0).toUpperCase() + theme.slice(1)} theme set`, 'info');
}

function toggleCompact(cb) {
  const sidebar = document.querySelector('.sidebar');
  if (!sidebar) return;
  sidebar.style.width = cb.checked ? '70px' : '';
  showToast(cb.checked ? 'Compact mode enabled' : 'Compact mode disabled', 'info');
}

function saveNotifPref(cb, type) {
  const labels = { email: 'Email notifications', push: 'Push notifications', critical: 'Critical alerts only' };
  showToast(`${labels[type] || type}: ${cb.checked ? 'enabled' : 'disabled'}`, 'info');
}

// =========================================================
// SHARED – CSS field input shake
// =========================================================

const style = document.createElement('style');
style.textContent = `.shake { animation: inputShake 0.4s ease-in-out !important; }
@keyframes inputShake { 0%,100%{transform:translateX(0)} 25%{transform:translateX(-6px)} 75%{transform:translateX(6px)} }`;
document.head.appendChild(style);

// =========================================================
// WINDOW RESIZE – Redraw charts
// =========================================================

let resizeTimeout;
window.addEventListener('resize', () => {
  clearTimeout(resizeTimeout);
  resizeTimeout = setTimeout(() => {
    // if ($('recChart')) drawLineChart('recChart', [
//   { color: 'rgb(34,197,94)', seed:0.9, amp:0.3,  base:0.5  },
//   { color: 'rgb(234,179,8)',seed:2.2, amp:0.2,  base:0.38 },
//   { color: 'rgb(239,68,68)',seed:3.5, amp:0.2,  base:0.28 },
// ]);
    if ($('recChart') && window.lastRecordedResult) {
  drawRecordedResultChart(
    window.lastRecordedResult.positive,
    window.lastRecordedResult.neutral,
    window.lastRecordedResult.negative
  );
}
    if ($('donutChart')) drawDonut('donutChart', [
      { pct:65, color:'#22c55e' },
      { pct:22, color:'#eab308' },
      { pct:13, color:'#ef4444' },
    ]);
  }, 200);
});

// Function to request OTP for password reset
async function requestResetOTP() {
    const email = document.getElementById('forgot-email');
    if (!email || !email.value.trim()) {
        showToast('Please enter your email', 'error');
        return;
    }

    const btn = document.getElementById('requestOtpBtn');
    btn.textContent = 'SENDING...';
    btn.disabled = true;

    try {
        const response = await fetch("http://127.0.0.1:8000/forgot-password", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ email: email.value })
        });

        const result = await response.json();

        if (response.ok) {
            showToast('OTP sent to your email!', 'success');
            // Hide step 1, show step 2
            document.getElementById('step-1-request').style.display = 'none';
            document.getElementById('step-2-reset').style.display = 'block';
        } else {
            showToast(result.detail, 'error');
            btn.textContent = 'SEND OTP';
            btn.disabled = false;
        }
    } catch (error) {
        showToast('Server error. Please try again.', 'error');
        btn.textContent = 'SEND OTP';
        btn.disabled = false;
    }
}

// Function to confirm new password with OTP
async function confirmPasswordReset() {
    const email = document.getElementById('forgot-email').value;
    const otp = document.getElementById('reset-otp').value;
    const newPassword = document.getElementById('reset-password').value;

    if (!otp || !newPassword) {
        showToast('Please fill all fields', 'error');
        return;
    }

    const btn = document.getElementById('resetBtn');
    btn.textContent = 'RESETTING...';
    btn.disabled = true;

    try {
        const response = await fetch("http://127.0.0.1:8000/reset-password", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ 
                email: email,
                otp: otp,
                new_password: newPassword
            })
        });

        const result = await response.json();

        if (response.ok) {
            showToast('Password reset successfully! Redirecting...', 'success');
            setTimeout(() => { window.location.href = 'signin.html'; }, 1500);
        } else {
            showToast(result.detail, 'error');
            btn.textContent = 'RESET PASSWORD';
            btn.disabled = false;
        }
    } catch (error) {
        showToast('Server error. Please try again.', 'error');
        btn.textContent = 'RESET PASSWORD';
        btn.disabled = false;
    }
}
// كود عرض آخر تسجيل دخول في الداشبورد
document.addEventListener("DOMContentLoaded", function() {
    const timeElement = document.getElementById('lastLoginTime');
    if (timeElement) {
        const savedTime = localStorage.getItem('lastLoginTime');
        if (savedTime) {
            timeElement.innerText = savedTime;
        } else {
            timeElement.innerText = "Just now";
        }
    }
});

(function loadDashboardResult() {
  const data = localStorage.getItem("lastAnalysisResult");
  if (!data) return;

  const dashVideo = document.getElementById("dashVideo");

  // ⭐ هذا أهم سطر (يحمي الكود)
  if (!dashVideo) return;

  const result = JSON.parse(data);

  document.getElementById("dashVideo").textContent = result.filename || "-";
  document.getElementById("dashStatus").textContent = result.status || "-";
  document.getElementById("dashEmotion").textContent = result.dominant_emotion || "-";

  document.getElementById("dashPositive").textContent =
    Math.round((result.positive || 0) * 100) + "%";

  document.getElementById("dashNeutral").textContent =
    Math.round((result.neutral || 0) * 100) + "%";

  document.getElementById("dashNegative").textContent =
    Math.round((result.negative || 0) * 100) + "%";

  document.getElementById("dashTime").textContent = result.analyzed_at || "-";

  // 🎨 لون النتيجة
  const emotionEl = document.getElementById("dashEmotion");

  if (emotionEl) {
    const emotion = (result.dominant_emotion || "").toLowerCase();

    emotionEl.classList.remove("emotion-positive", "emotion-neutral", "emotion-negative");

    if (emotion === "positive") {
      emotionEl.classList.add("emotion-positive");
    } else if (emotion === "neutral") {
      emotionEl.classList.add("emotion-neutral");
    } else if (emotion === "negative") {
      emotionEl.classList.add("emotion-negative");
    }
  }
})();