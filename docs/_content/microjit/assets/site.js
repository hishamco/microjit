// MicroJit documentation client script (derived from Douze / Fluid / GregsEx docs, MIT):
// theme toggle, mobile navigation, tabs, copy buttons, active outline tracking and Pagefind search.

const root = document.documentElement;

function currentTheme() {
  return root.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
}

document.querySelector("[data-theme-toggle]")?.addEventListener("click", () => {
  const next = currentTheme() === "dark" ? "light" : "dark";
  root.dataset.theme = next;
  try { localStorage.setItem("microjit-theme", next); } catch {}
});

const menu = document.querySelector("[data-menu]");
menu?.addEventListener("click", () => {
  const open = document.body.classList.toggle("nav-open");
  menu.setAttribute("aria-expanded", String(open));
});
document.addEventListener("click", (event) => {
  if (document.body.classList.contains("nav-open") && !event.target.closest(".sidebar, [data-menu]")) {
    document.body.classList.remove("nav-open");
    menu?.setAttribute("aria-expanded", "false");
  }
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && document.body.classList.contains("nav-open")) {
    document.body.classList.remove("nav-open");
    menu?.setAttribute("aria-expanded", "false");
  }
});
document.querySelector(".sidebar [aria-current='page']")?.scrollIntoView({ block: "center" });

// Copy buttons
async function copy(button, text) {
  try {
    await navigator.clipboard.writeText(text);
    const label = button.textContent;
    button.textContent = "Copied";
    button.classList.add("is-copied");
    setTimeout(() => { button.textContent = label; button.classList.remove("is-copied"); }, 1600);
  } catch {}
}

document.addEventListener("click", (event) => {
  const codeButton = event.target.closest(".code-copy");
  if (codeButton) copy(codeButton, codeButton.dataset.code ?? "");
  const copyButton = event.target.closest("[data-copy]");
  if (copyButton) copy(copyButton, copyButton.closest("[data-copy-root]")?.querySelector("code")?.textContent ?? "");
});

// Active outline tracking
const outlineLinks = [...document.querySelectorAll(".outline a")];
if (outlineLinks.length) {
  const targets = outlineLinks.map((a) => document.getElementById(decodeURIComponent(a.hash.slice(1)))).filter(Boolean);
  const update = () => {
    let active = targets[0];
    for (const t of targets) if (t.getBoundingClientRect().top < 120) active = t;
    outlineLinks.forEach((a) => a.classList.toggle("is-active", active && a.hash === `#${active.id}`));
  };
  addEventListener("scroll", update, { passive: true });
  update();
}

// Pagefind search modal (lazy-loaded)
const dialog = document.querySelector("[data-search-dialog]");
let searchLoaded = false;

async function openSearch() {
  if (!dialog) return;
  if (!searchLoaded) {
    searchLoaded = true;
    const base = document.querySelector("[data-pagefind-ui]").dataset.base;
    const css = document.createElement("link");
    css.rel = "stylesheet";
    css.href = `${base}pagefind/pagefind-ui.css`;
    document.head.append(css);
    await new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = `${base}pagefind/pagefind-ui.js`;
      script.onload = resolve;
      script.onerror = reject;
      document.head.append(script);
    }).then(() => {
      new PagefindUI({ element: "#search", showSubResults: true, showImages: false, resetStyles: false });
    }).catch(() => {
      document.querySelector("#search").textContent = "Search is available once the site is built with Pagefind.";
    });
  }
  dialog.showModal();
  setTimeout(() => dialog.querySelector("input")?.focus(), 30);
}

document.querySelector("[data-search-open]")?.addEventListener("click", openSearch);
dialog?.addEventListener("click", (event) => { if (event.target === dialog) dialog.close(); });
document.addEventListener("keydown", (event) => {
  const typing = event.target.closest?.("input, textarea, [contenteditable]");
  if (!typing && (event.key === "/" || (event.key === "k" && (event.metaKey || event.ctrlKey)))) {
    event.preventDefault();
    openSearch();
  }
});
