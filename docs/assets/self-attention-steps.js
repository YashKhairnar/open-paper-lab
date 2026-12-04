const walkthrough = document.querySelector("[data-attention-steps]");
if (!walkthrough) throw new Error("Self-attention walkthrough container is missing.");
const steps = [...walkthrough.querySelectorAll("[data-attention-step]")];
const controls = walkthrough.querySelector("[data-attention-controls]");
const status = walkthrough.querySelector("[data-attention-status]");
const back = walkthrough.querySelector("[data-attention-back]");
const next = walkthrough.querySelector("[data-attention-next]");
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
const easeOut = "cubic-bezier(0.23, 1, 0.32, 1)";
let current = 0;
let animations = [];

function showStep(index) {
  const step = steps[index];
  steps.forEach((panel, position) => {
    panel.hidden = position !== index;
  });
  back.setAttribute("aria-disabled", String(index === 0));
  next.setAttribute("aria-disabled", String(index === steps.length - 1));
  status.textContent = `Step ${index + 1} of ${steps.length}`;
  status.setAttribute("aria-label", `${status.textContent}. ${step.querySelector("h4").textContent}`);
}

function animateStep(step) {
  const fills = [...step.querySelectorAll("[data-attention-fill]")];
  if (reducedMotion.matches || fills.length === 0) {
    return [
      step.animate([{ opacity: 0.6 }, { opacity: 1 }], {
        duration: reducedMotion.matches ? 125 : 180,
        easing: easeOut,
      }),
    ];
  }

  return fills.map((fill, index) =>
    fill.animate(
      [
        { transform: "scaleX(0.9)", opacity: 0.35 },
        { transform: "scaleX(1)", opacity: 1 },
      ],
      { duration: 180, delay: index * 35, easing: easeOut, fill: "backwards" }
    )
  );
}

function moveStep(offset, event) {
  const index = current + offset;
  if (index < 0 || index >= steps.length) return;

  animations.forEach((animation) => animation.cancel());
  animations = [];
  current = index;
  showStep(current);

  if (event.detail > 0 && typeof steps[current].animate === "function") {
    animations = animateStep(steps[current]);
  }
}

back.addEventListener("click", (event) => moveStep(-1, event));
next.addEventListener("click", (event) => moveStep(1, event));
showStep(current);
controls.hidden = false;
