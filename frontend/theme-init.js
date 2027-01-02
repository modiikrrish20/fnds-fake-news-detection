// Pre-paint theme bootstrap (CSP-safe external script; eliminates dark-mode FOUC)
(function () {
    try {
        var saved = localStorage.getItem("theme");
        var theme = saved === "dark" || saved === "light"
            ? saved
            : (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
        document.documentElement.setAttribute("data-theme", theme);
        document.documentElement.style.colorScheme = theme;
    } catch (_e) {
        document.documentElement.setAttribute("data-theme", "light");
        document.documentElement.style.colorScheme = "light";
    }
})();
