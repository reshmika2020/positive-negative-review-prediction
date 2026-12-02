(function () {
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));

  /* ---------- toast popups ---------- */
  function closeToast(t) { t.classList.add("hide"); setTimeout(() => t.remove(), 300); }
  $$("[data-toast]").forEach((t, i) => {
    setTimeout(() => closeToast(t), 4500 + i * 600);
    $(".toast-x", t).addEventListener("click", () => closeToast(t));
  });

  /* ---------- modal helpers ---------- */
  function openModal(m) { m.classList.add("open"); }
  function closeModal(m) { m.classList.remove("open"); }
  $$(".modal-backdrop").forEach(m => {
    m.addEventListener("click", e => { if (e.target === m) closeModal(m); });
    $$("[data-close]", m).forEach(b => b.addEventListener("click", () => closeModal(m)));
  });
  document.addEventListener("keydown", e => {
    if (e.key === "Escape") $$(".modal-backdrop.open").forEach(closeModal);
  });

  /* ---------- confirm popup for delete forms ---------- */
  const confirmModal = $("#confirmModal");
  let pendingForm = null;
  $$(".confirm-form").forEach(f => {
    f.addEventListener("submit", e => {
      e.preventDefault();
      pendingForm = f;
      $("#confirmText").textContent = f.dataset.message || "This action cannot be undone.";
      openModal(confirmModal);
    });
  });
  const yes = $("#confirmYes");
  if (yes) yes.addEventListener("click", () => { if (pendingForm) pendingForm.submit(); });

  /* ---------- result popup: animate confidence meter ---------- */
  $$(".meter-fill[data-width]").forEach((el, i) => {
    setTimeout(() => { el.style.width = el.dataset.width + "%"; }, 250 + i * 90);
  });

  /* ---------- animated counters ---------- */
  $$("[data-count]").forEach(el => {
    const target = parseInt(el.dataset.count, 10) || 0;
    const steps = 24; let i = 0;
    const timer = setInterval(() => {
      i++; el.textContent = Math.round(target * i / steps);
      if (i >= steps) clearInterval(timer);
    }, 20);
  });

  /* ---------- password show / hide ---------- */
  $$("[data-toggle]").forEach(b => b.addEventListener("click", () => {
    const input = document.getElementById(b.dataset.toggle);
    const show = input.type === "password";
    input.type = show ? "text" : "password";
    b.textContent = show ? "Hide" : "Show";
  }));

  /* ---------- analyze page: char counter, samples, loading state ---------- */
  const review = $("#review");
  if (review) {
    const count = $("#count");
    const update = () => { count.textContent = review.value.length; };
    review.addEventListener("input", update); update();
    $$("[data-sample]").forEach(b => b.addEventListener("click", () => {
      review.value = b.dataset.sample; update(); review.focus();
    }));
    $("#analyzeForm").addEventListener("submit", () => {
      const btn = $("#analyzeBtn"); btn.classList.add("loading"); btn.textContent = "Analyzing...";
    });
  }

  /* ---------- CSV dropzone ---------- */
  const dz = $("#dropzone"), file = $("#csvfile");
  if (dz && file) {
    const show = () => { if (file.files.length) $("#dropText").textContent = file.files[0].name; };
    file.addEventListener("change", show);
    ["dragenter", "dragover"].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.add("drag"); }));
    ["dragleave", "drop"].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.remove("drag"); }));
    dz.addEventListener("drop", e => { file.files = e.dataTransfer.files; show(); });
  }
})();
