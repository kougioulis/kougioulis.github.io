// Pixelated wipe effect of the profile pic, driven by the mouse.
//
// Hovering the profile pic with the cursor (either from left or right) reveals a
// second profile pic (by cfg.reveal) on a canvas over it. 
// Key points:
//   - the side the cursor enters from (either left or right) sets the wiping direction,
//   - how far the cursor is inside the picture sets how far the wiping goes,
//   - each block pixelates first and then becomes sharp so that the front of wipe is
//     a pixel band band
//   - during mouse leave the wipe fades back to nothing.
//
(function () {
  const cfg = window.PROFILE_PIXELATE;
  const img = document.querySelector(".profile img");
  if (!cfg || !img || matchMedia("(prefers-reduced-motion: reduce)").matches) return;

  const N = cfg.blocks || 25; // grid is N x N blocks
  const BAND = 0.25; // width of the pixelated band at the wipe front (fraction of the pic)
  const FOLLOW_MS = 60; // easing speed while following the cursor
  const LEAVE_MS = cfg.leave_ms || 350; // slower easing after the cursor leaves

  const reveal = new Image();
  reveal.src = cfg.reveal;

  // Put the canvas in the same grid cell as the <img>
  img.parentElement.style.display = "grid";
  img.style.gridArea = "1 / 1";
  const canvas = document.createElement("canvas");
  Object.assign(canvas.style, { gridArea: "1 / 1", width: "100%", pointerEvents: "none", borderRadius: "50%" });
  canvas.width = canvas.height = 1; // square
  img.parentElement.appendChild(canvas);
  const ctx = canvas.getContext("2d");

  // Small random delay per block to make it ragged
  const jitter = Array.from({ length: N * N }, () => Math.random() * 0.15);

  let sharp, coarse; // reveal image at full size and at N x N (one pixel per block)
  let progress = 0; // current wipe position, 0 (none) .. 1 (fully revealed)
  let goal = 0; // where progress is heading
  let fromLeft = true, leaving = false, raf = 0, last = 0;

  // Reveal image, center-cropped to a square, drawn at s x s.
  function squareCrop(s) {
    const c = document.createElement("canvas");
    c.width = c.height = s;
    const w = reveal.naturalWidth, h = reveal.naturalHeight, m = Math.min(w, h);
    c.getContext("2d").drawImage(reveal, (w - m) / 2, (h - m) / 2, m, m, 0, 0, s, s);
    return c;
  }

  function draw() {
    const size = Math.round(img.clientWidth * devicePixelRatio);
    if (canvas.width !== size) {
      // first draw or picture resized: rebuild buffers
      canvas.width = canvas.height = size;
      sharp = squareCrop(size);
      coarse = squareCrop(N);
    }
    const b = size / N; // block size in canvas pixels
    ctx.clearRect(0, 0, size, size);
    ctx.imageSmoothingEnabled = false; // upscale coarse pixels as hard squares

    for (let y = 0; y < N; y++) {
      for (let x = 0; x < N; x++) {
        // distance of this col from the side the wipe started (0..1)
        const dist = (fromLeft ? x : N - 1 - x) / N;
        // block state: <= 0 not reached, 0..1 inside the pixelated band, >= 1 passed (sharp)
        const t = (progress * (1 + BAND) - dist - jitter[y * N + x]) / BAND;
        if (t <= 0) continue; // leave transparent: original photo shows through
        if (t >= 1) ctx.drawImage(sharp, x * b, y * b, b, b, x * b, y * b, b, b);
        else ctx.drawImage(coarse, x, y, 1, 1, x * b, y * b, b + 1, b + 1); // +1 hides seams
      }
    }
  }

  // Animation loop
  function tick(now) {
    const dt = last ? now - last : 16;
    last = now;
    // exponential ease
    progress += (goal - progress) * (1 - Math.exp(-dt / (leaving ? LEAVE_MS : FOLLOW_MS)));
    if (Math.abs(goal - progress) < 0.002) progress = goal;
    draw();
    if (progress !== goal) raf = requestAnimationFrame(tick);
    else raf = last = 0;
  }

  function onMouse(e) {
    // reveal image not yet loaded
    if (!reveal.naturalWidth) return;
    const r = img.getBoundingClientRect();
    const x = (e.clientX - r.left) / r.width; // cursor position across the pic, 0..1
    if (e.type === "mouseenter") fromLeft = x < 0.5;
    leaving = e.type === "mouseleave";
    goal = leaving ? 0 : Math.min(1, Math.max(0, fromLeft ? x : 1 - x));
    if (!raf) raf = requestAnimationFrame(tick);
  }

  for (const type of ["mouseenter", "mousemove", "mouseleave"]) img.addEventListener(type, onMouse);
})();
