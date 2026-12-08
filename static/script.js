const EMOTION_META = {
  joy:      { emoji: "😄", hex: "#10b981", rgb: "16, 185, 129" },
  love:     { emoji: "❤️", hex: "#ec4899", rgb: "236, 72, 153" },
  surprise: { emoji: "😲", hex: "#f59e0b", rgb: "245, 158, 11" },
  sadness:  { emoji: "😢", hex: "#3b82f6", rgb: "59, 130, 246" },
  fear:     { emoji: "😨", hex: "#8b5cf6", rgb: "139, 92, 246" },
  anger:    { emoji: "😡", hex: "#ef4444", rgb: "239, 68, 68" }
};

const form = document.getElementById("emotionForm");
const textInput = document.getElementById("textInput");
const textareaWrapper = document.querySelector(".textarea-wrapper");
const charCount = document.getElementById("charCount");
const analyzeBtn = document.getElementById("analyzeBtn");
const clearBtn = document.getElementById("clearBtn");
const errorBanner = document.getElementById("errorBanner");

const resultCard = document.getElementById("resultCard");
const resEmoji = document.getElementById("resEmoji");
const resLabel = document.getElementById("resLabel");
const resConfidence = document.getElementById("resConfidence");
const barsList = document.getElementById("barsList");

const statusDot = document.getElementById("statusDot");
const statusText = document.getElementById("statusText");

// 1. Check Backend / Model Health on Load
async function checkHealth() {
  try {
    const res = await fetch("/health");
    if (!res.ok) throw new Error("Health endpoint unreachable");
    const data = await res.json();

    if (data.model_loaded) {
      statusDot.className = "status-indicator online";
      statusText.textContent = "BiGRU Model Ready";
    } else {
      statusDot.className = "status-indicator";
      statusText.textContent = "Warming Up Model...";
    }
  } catch {
    statusDot.className = "status-indicator offline";
    statusText.textContent = "Server Offline";
  }
}

checkHealth();

// 2. Character Counter & Keyboard Shortcut (Ctrl/Cmd + Enter)
textInput.addEventListener("input", () => {
  charCount.textContent = `${textInput.value.length} / 2000`;
  errorBanner.style.display = "none";
});

textInput.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    e.preventDefault();
    form.requestSubmit();
  }
});

// 3. Preset Chips
document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    textInput.value = chip.dataset.text;
    charCount.textContent = `${textInput.value.length} / 2000`;
    errorBanner.style.display = "none";
    form.requestSubmit();
  });
});

// 4. Clear Handler
clearBtn.addEventListener("click", () => {
  textInput.value = "";
  charCount.textContent = "0 / 2000";
  errorBanner.style.display = "none";
  resultCard.classList.add("is-idle");
  setThemeAccent("#6366f1", "99, 102, 241");
  textInput.focus();
});

// 5. Submit & Inference
form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const rawText = textInput.value;

  if (!rawText.trim()) {
    showError("Please enter non-empty text to analyze.");
    return;
  }

  setLoading(true);
  errorBanner.style.display = "none";

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: rawText })
    });

    const data = await response.json();

    if (!response.ok) {
      const detail = Array.isArray(data.detail)
        ? data.detail.map((err) => err.msg).join(", ")
        : data.detail || "Inference failed.";
      throw new Error(detail);
    }

    renderPrediction(data);
  } catch (err) {
    showError(err.message);
  } finally {
    setLoading(false);
  }
});

function setLoading(isLoading) {
  analyzeBtn.disabled = isLoading;
  analyzeBtn.querySelector(".btn-label").textContent = isLoading
    ? "Running Inference..."
    : "Analyze Sequence";
  textareaWrapper.classList.toggle("is-scanning", isLoading);
}

function showError(msg) {
  errorBanner.textContent = msg;
  errorBanner.style.display = "block";
}

function setThemeAccent(hex, rgb) {
  document.documentElement.style.setProperty("--accent", hex);
  document.documentElement.style.setProperty("--accent-rgb", rgb);
}

// 6. Smooth Number Counter Animation
function animateValue(el, target, duration = 650) {
  const start = 0;
  const startTime = performance.now();

  function tick(now) {
    const elapsed = now - startTime;
    const progress = Math.min(elapsed / duration, 1);
    // Ease-out cubic
    const eased = 1 - Math.pow(1 - progress, 3);
    const current = start + (target - start) * eased;
    el.textContent = current.toFixed(2);
    if (progress < 1) requestAnimationFrame(tick);
  }

  requestAnimationFrame(tick);
}

// 7. Render Telemetry Results
function renderPrediction(data) {
  // Backend returns "joy 😄" -> extract clean lowercase label ("joy")
  const cleanLabel = data.predicted_emotion.split(" ")[0].toLowerCase();
  const meta = EMOTION_META[cleanLabel] || {
    emoji: "✨",
    hex: "#6366f1",
    rgb: "99, 102, 241"
  };

  setThemeAccent(meta.hex, meta.rgb);
  resultCard.classList.remove("is-idle");

  // Re-trigger emoji spring animation
  resEmoji.style.animation = "none";
  void resEmoji.offsetWidth;
  resEmoji.style.animation = "";

  resEmoji.textContent = meta.emoji;
  resLabel.textContent = cleanLabel;
  animateValue(resConfidence, Number(data.confidence));

  // Sort probabilities descending
  const sortedEntries = Object.entries(data.all_probability).sort(
    (a, b) => b[1] - a[1]
  );

  barsList.innerHTML = "";

  sortedEntries.forEach(([label, prob], index) => {
    const itemMeta = EMOTION_META[label] || meta;
    const isTop = index === 0;
    const clampedPct = Math.max(0, Math.min(100, Number(prob)));

    const row = document.createElement("div");
    row.className = `bar-item ${isTop ? "is-top" : ""}`;
    row.style.animationDelay = `${index * 55}ms`;

    row.innerHTML = `
      <div class="bar-meta">
        <span class="bar-label">
          <span>${itemMeta.emoji}</span>
          <span>${label}</span>
        </span>
        <span class="bar-value">${clampedPct.toFixed(2)}%</span>
      </div>
      <div class="bar-track">
        <div class="bar-fill" style="background: ${itemMeta.hex};"></div>
      </div>
    `;

    barsList.appendChild(row);

    // Trigger smooth bar fill on next frame
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        row.querySelector(".bar-fill").style.width = `${clampedPct}%`;
      });
    });
  });
}