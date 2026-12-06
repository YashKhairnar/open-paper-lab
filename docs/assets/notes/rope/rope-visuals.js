(() => {
  const shiftFigure = document.querySelector("[data-rope-shift]");
  const cacheFigure = document.querySelector("[data-rope-cache]");

  if (shiftFigure) {
    const shift = shiftFigure.querySelector("#rope-shift");
    const offset = shiftFigure.querySelector("#rope-offset");
    const shiftValue = shiftFigure.querySelector("#rope-shift-value");
    const offsetValue = shiftFigure.querySelector("#rope-offset-value");
    const angleGap = shiftFigure.querySelector("#rope-angle-gap");
    const keyToken = shiftFigure.querySelector("[data-rope-key-token]");
    const panels = Array.from(shiftFigure.querySelectorAll("[data-rope-panel]"), (element) => ({
      queryPosition: element.querySelector("[data-rope-query-position]"),
      keyPosition: element.querySelector("[data-rope-key-position]"),
      dot: element.querySelector("[data-rope-dot]"),
      query: element.querySelector("[data-rope-query]"),
      key: element.querySelector("[data-rope-key]"),
      arc: element.querySelector("[data-rope-angle]"),
    }));

    const signed = (number) => {
      const sign = number > 0 ? "+" : number < 0 ? "−" : "";
      return `${sign}${Math.abs(number)}`;
    };

    const signedTokens = (number) => `${signed(number)} ${Math.abs(number) === 1 ? "token" : "tokens"}`;

    function drawPair(panel, queryPosition, delta) {
      const keyPosition = queryPosition + delta;
      const keyDirection = keyPosition + Math.PI / 2;
      const angle = delta + Math.PI / 2;
      // SVG's y-axis points down, so a positive mathematical turn uses a negative SVG angle.
      const toSvgRotation = (radians) => `rotate(${(-radians * 180) / Math.PI} 90 90)`;
      const radius = 32;
      const endX = 90 + radius * Math.cos(angle);
      const endY = 90 - radius * Math.sin(angle);
      panel.queryPosition.textContent = queryPosition;
      panel.keyPosition.textContent = keyPosition;
      const dot = Math.cos(queryPosition) * Math.cos(keyDirection) + Math.sin(queryPosition) * Math.sin(keyDirection);
      panel.dot.textContent = Math.abs(dot) < 1e-12 ? "0.0000" : dot.toFixed(4);
      panel.query.setAttribute("transform", toSvgRotation(queryPosition));
      panel.key.setAttribute("transform", toSvgRotation(keyDirection));
      panel.arc.setAttribute("transform", toSvgRotation(queryPosition));
      panel.arc.setAttribute("d", `M122 90 A32 32 0 0 0 ${endX} ${endY}`);
    }

    function updateShift() {
      const commonShift = shift.valueAsNumber;
      const delta = offset.valueAsNumber;
      shiftValue.value = signedTokens(commonShift);
      offsetValue.value = signedTokens(delta);
      shift.setAttribute("aria-valuetext", shiftValue.value);
      const token = ["cats", "sit", "still"][delta + 1];
      offset.setAttribute("aria-valuetext", `${token}, ${offsetValue.value}`);
      keyToken.textContent = token;
      angleGap.value = `${(delta + Math.PI / 2).toFixed(3)} rad`;
      drawPair(panels[0], 1, delta);
      drawPair(panels[1], 1 + commonShift, delta);
    }

    shift.addEventListener("input", updateShift);
    offset.addEventListener("input", updateShift);
    updateShift();
    shiftFigure.querySelector(".rope-controls").hidden = false;
  }

  if (cacheFigure) {
    const positionInput = cacheFigure.querySelector("#rope-cache-position");
    const positionValue = cacheFigure.querySelector("#rope-cache-position-value");
    const index = cacheFigure.querySelector("[data-rope-cache-index]");
    const query = cacheFigure.querySelector("[data-rope-cache-query]");
    const key = cacheFigure.querySelector("[data-rope-cache-key]");
    const rotatedQuery = cacheFigure.querySelector("[data-rope-cache-query-rotated]");
    const rotatedKey = cacheFigure.querySelector("[data-rope-cache-key-rotated]");
    const activeQuery = cacheFigure.querySelector("[data-rope-cache-active-query]");
    const slots = Array.from(cacheFigure.querySelectorAll("[data-rope-slot]"));

    function updateCache() {
      const position = positionInput.valueAsNumber;
      const subscript = "₀₁₂₃₄"[position];
      positionValue.value = String(position);
      index.textContent = position;
      query.textContent = `q${subscript}`;
      key.textContent = `k${subscript}`;
      rotatedQuery.textContent = activeQuery.textContent = `q′${subscript}`;
      rotatedKey.textContent = `k′${subscript}`;

      slots.forEach((slot, keyPosition) => {
        slot.hidden = keyPosition > position;
        const isNew = keyPosition === position;
        slot.dataset.ropeSlot = isNew ? "new" : "cached";
        slot.querySelector("[data-rope-cache-state]").textContent = isNew ? "New" : "Cached";
        slot.querySelector("[data-rope-cache-offset]").textContent = keyPosition - position;
      });
    }

    positionInput.addEventListener("input", updateCache);
    updateCache();
    cacheFigure.querySelector(".rope-controls").hidden = false;
  }
})();
