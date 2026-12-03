// Pixelated-style wipe from profile image to hover image, starting at the side the cursor enters.
(function () {
  const img = document.querySelector(".profile img");
  const hoverSrc = window.PROFILE_HOVER_SRC;
  if (!img || !hoverSrc || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;

  const N = 25; // blocks per side
  const DURATION = 750; // duration in ms
  const WINDOW = 0.25; // fraction of progress each block spends pixelated

  const target = new Image();
  target.src = hoverSrc;

  // Stack canvas on img in one grid cell: browser aligns them, no measuring.
  const wrap = img.parentElement;
  wrap.style.display = "grid";
  img.style.gridArea = "1 / 1";
  const canvas = document.createElement("canvas");
  Object.assign(canvas.style, {
    gridArea: "1 / 1",
    width: "100%",
    height: "auto",
    borderRadius: "50%",
    pointerEvents: "none",
    opacity: "0",
  });
  canvas.width = canvas.height = 1; // square from start
  wrap.appendChild(canvas);
  const ctx = canvas.getContext("2d");

  const jitter = Array.from({ length: N * N }, () => Math.random());
  let progress = 0, goal = 0, fromLeft = true, last = 0, raf = 0;
  let size = 0, full = [], small = [];

  // Draw image into a square canvas with object-fit: cover semantics.
  function cover(src, s) {
    const c = document.createElement("canvas");
    c.width = c.height = s;
    const w = src.naturalWidth, h = src.naturalHeight, m = Math.min(w, h);
    c.getContext("2d").drawImage(src, (w - m) / 2, (h - m) / 2, m, m, 0, 0, s, s);

    return c;
  }

  function prepare() {
    size = Math.round(img.clientWidth * devicePixelRatio);
    canvas.width = canvas.height = size;
    full = [null, cover(target, size)];
    small = [null, cover(target, N)];
  }

  function draw() {
    const b = size / N;
    ctx.imageSmoothingEnabled = false;

    for (let y = 0; y < N; y++) {
      for (let x = 0; x < N; x++) {
        const col = fromLeft ? x : N - 1 - x;
        const start = (col / N) * (1 - WINDOW) * 0.8 + jitter[y * N + x] * (1 - WINDOW) * 0.2;
        const t = (progress - start) / WINDOW;
        const dx = x * b, dy = y * b;
        if (t <= 0) ctx.clearRect(dx, dy, b + 1, b + 1); // real <img> shows through
        else if (t >= 1) ctx.drawImage(full[1], dx, dy, b, b, dx, dy, b, b);
        else ctx.drawImage(small[1], x, y, 1, 1, dx, dy, b + 1, b + 1);
      }
    }
  }

  function tick(now) {
    const dt = last ? now - last : 16;
    last = now;
    const step = dt / DURATION;
    progress = goal > progress ? Math.min(goal, progress + step) : Math.max(goal, progress - step);
    draw();
    canvas.style.opacity = progress > 0 ? "1" : "0";
    if (progress !== goal) raf = requestAnimationFrame(tick);
    else { raf = 0; last = 0; }
  }

  function start(e, g) {
    if (!target.complete || !target.naturalWidth) return;
    const r = img.getBoundingClientRect();
    fromLeft = e.clientX < r.left + r.width / 2;
    if (g === 1 && progress === 0) prepare();
    goal = g;
    if (!raf) raf = requestAnimationFrame(tick);
  }

  img.addEventListener("mouseenter", (e) => start(e, 1));
  img.addEventListener("mouseleave", (e) => start(e, 0));
})();
