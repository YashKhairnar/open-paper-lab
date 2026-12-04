(() => {
  const page = document.documentElement;
  const systemTheme = window.matchMedia('(prefers-color-scheme: dark)');
  const storageKey = 'open-paper-lab-reading-theme';
  let preference;

  try {
    preference = localStorage.getItem(storageKey);
  } catch {
    // The system theme is still available when storage is blocked.
  }

  function applyTheme(button) {
    const dark = preference === 'dark' || (preference !== 'light' && systemTheme.matches);
    page.dataset.theme = dark ? 'dark' : 'light';
    button?.setAttribute('aria-pressed', String(dark));
  }

  applyTheme();

  document.addEventListener('DOMContentLoaded', () => {
    const button = document.querySelector('.theme-toggle');
    applyTheme(button);
    button.addEventListener('click', () => {
      preference = page.dataset.theme === 'dark' ? 'light' : 'dark';
      applyTheme(button);
      try {
        localStorage.setItem(storageKey, preference);
      } catch {
        // Keep the selected theme for the current page.
      }
    });
    systemTheme.addEventListener('change', () => applyTheme(button));
    button.hidden = false;
  });
})();
