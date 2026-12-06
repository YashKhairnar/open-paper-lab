(() => {
  const demo = document.querySelector("[data-rotation-demo]");
  if (!demo) return;

  const slider = demo.querySelector("[data-rotation-slider]");
  const angleOutput = demo.querySelector("[data-rotation-angle]");
  const vector = demo.querySelector("[data-rotation-vector]");
  const vectorLabel = demo.querySelector("[data-rotation-vector-label]");
  const arc = demo.querySelector("[data-rotation-arc]");
  const arcLabel = demo.querySelector("[data-rotation-arc-label]");
  const xOutput = demo.querySelector("[data-rotation-x]");
  const yOutput = demo.querySelector("[data-rotation-y]");
  const lengthOutput = demo.querySelector("[data-rotation-length]");
  const status = demo.querySelector("[data-rotation-status]");
  const stepButton = demo.querySelector("[data-rotation-step]");
  const playButton = demo.querySelector("[data-rotation-play]");
  const resetButton = demo.querySelector("[data-rotation-reset]");

  const center = { x: 320, y: 210 };
  const scale = 70;
  const source = { x: 2.4, y: 1.1 };
  const sourceAngle = Math.atan2(source.y, source.x);
  const length = Math.hypot(source.x, source.y);
  const arcRadius = 58;
  let frame = null;
  let previousTime = null;

  function format(value) {
    const rounded = Math.abs(value) < 0.005 ? 0 : value;
    return rounded.toFixed(2);
  }

  function pointAt(angle, radius) {
    return {
      x: center.x + Math.cos(angle) * radius,
      y: center.y - Math.sin(angle) * radius,
    };
  }

  function updateArc(phi) {
    if (Math.abs(phi) < 0.0001) {
      arc.setAttribute("d", "");
      arcLabel.setAttribute("visibility", "hidden");
      return;
    }

    const start = pointAt(sourceAngle, arcRadius);
    const end = pointAt(sourceAngle + phi, arcRadius);
    const largeArc = Math.abs(phi) > Math.PI ? 1 : 0;
    const sweep = phi > 0 ? 0 : 1;
    arc.setAttribute("d", `M ${start.x} ${start.y} A ${arcRadius} ${arcRadius} 0 ${largeArc} ${sweep} ${end.x} ${end.y}`);

    const middle = pointAt(sourceAngle + phi / 2, arcRadius + 18);
    arcLabel.setAttribute("x", middle.x.toFixed(2));
    arcLabel.setAttribute("y", middle.y.toFixed(2));
    arcLabel.setAttribute("visibility", "visible");
  }

  function update(angle, announce = false) {
    const radians = (angle * Math.PI) / 180;
    const cos = Math.cos(radians);
    const sin = Math.sin(radians);
    const rotated = {
      x: source.x * cos - source.y * sin,
      y: source.x * sin + source.y * cos,
    };
    const endpoint = {
      x: center.x + rotated.x * scale,
      y: center.y - rotated.y * scale,
    };

    slider.value = String(Math.round(angle));
    angleOutput.textContent = `${Math.round(angle)}°`;
    vector.setAttribute("x2", endpoint.x.toFixed(2));
    vector.setAttribute("y2", endpoint.y.toFixed(2));
    vectorLabel.setAttribute("x", (endpoint.x + (rotated.x >= 0 ? 12 : -58)).toFixed(2));
    vectorLabel.setAttribute("y", (endpoint.y + (rotated.y >= 0 ? -12 : 24)).toFixed(2));
    xOutput.textContent = format(rotated.x);
    yOutput.textContent = format(rotated.y);
    lengthOutput.textContent = format(length);
    updateArc(radians);

    if (announce) status.textContent = `Rotation angle ${Math.round(angle)} degrees. Rotated vector ${format(rotated.x)}, ${format(rotated.y)}.`;
  }

  function stop() {
    if (frame !== null) cancelAnimationFrame(frame);
    frame = null;
    previousTime = null;
    playButton.textContent = "Play";
    playButton.setAttribute("aria-pressed", "false");
  }

  function tick(time) {
    if (previousTime === null) previousTime = time;
    const elapsed = time - previousTime;
    previousTime = time;
    let angle = Number(slider.value) + elapsed * 0.06;
    if (angle > 180) angle = -180 + (angle - 180);
    update(angle);
    frame = requestAnimationFrame(tick);
  }

  slider.addEventListener("input", () => {
    stop();
    update(Number(slider.value));
  });
  slider.addEventListener("change", () => update(Number(slider.value), true));

  stepButton.addEventListener("click", () => {
    stop();
    let angle = Number(slider.value) + 15;
    if (angle > 180) angle -= 360;
    update(angle, true);
  });

  playButton.addEventListener("click", () => {
    if (frame !== null) {
      stop();
      status.textContent = `Animation paused at ${slider.value} degrees.`;
      return;
    }
    playButton.textContent = "Pause";
    playButton.setAttribute("aria-pressed", "true");
    status.textContent = "Rotation animation playing.";
    frame = requestAnimationFrame(tick);
  });

  resetButton.addEventListener("click", () => {
    stop();
    update(45, true);
  });

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) stop();
  });

  update(Number(slider.value));
})();
