/* Local Tool Bench: progressive enhancement for the leaderboard and the report pages.
   Vanilla JS, no dependencies. Every page is complete without this file. */
(function () {
  "use strict";

  var doc = document;
  var root = doc.documentElement;
  var THEME_KEY = "ltb-theme";
  var FIT_RATIO = 0.78;

  function $(selector, scope) { return (scope || doc).querySelector(selector); }
  function $$(selector, scope) { return Array.prototype.slice.call((scope || doc).querySelectorAll(selector)); }
  function storedTheme() {
    try { return window.localStorage.getItem(THEME_KEY); } catch (err) { return null; }
  }

  /* ----- theme (leaderboard and report pages) ----- */
  function isDark() { return root.getAttribute("data-theme") === "dark"; }
  function syncTheme() {
    var btn = doc.getElementById("theme");
    if (!btn) { return; }
    var next = isDark() ? "light" : "dark";
    btn.setAttribute("aria-label", "Switch to " + next + " theme");
    btn.setAttribute("title", "Switch to " + next + " theme");
  }
  function setTheme(theme) {
    root.setAttribute("data-theme", theme);
    try { window.localStorage.setItem(THEME_KEY, theme); } catch (err) { /* private mode: keep the in-page choice */ }
    syncTheme();
  }
  if (window.matchMedia) {
    /* Follow the OS preference for as long as the visitor has not made a choice. */
    var query = window.matchMedia("(prefers-color-scheme: dark)");
    var followSystem = function (ev) {
      if (!storedTheme()) { root.setAttribute("data-theme", ev.matches ? "dark" : "light"); syncTheme(); }
    };
    if (query.addEventListener) { query.addEventListener("change", followSystem); }
    else if (query.addListener) { query.addListener(followSystem); }
  }
  syncTheme();

  /* ----- copy command ----- */
  function flash(btn, text) {
    var label = btn.getAttribute("data-label") || btn.textContent;
    btn.setAttribute("data-label", label);
    btn.textContent = text;
    window.clearTimeout(btn._timer);
    btn._timer = window.setTimeout(function () { btn.textContent = label; }, 1800);
  }
  function copyFallback(btn, text) {
    var area = doc.createElement("textarea"), ok = false;
    area.value = text;
    area.style.position = "fixed";
    area.style.opacity = "0";
    doc.body.appendChild(area);
    area.select();
    try { ok = doc.execCommand("copy"); } catch (err) { ok = false; }
    area.parentNode.removeChild(area);
    flash(btn, ok ? "Copied" : "Copy failed");
  }
  function copy(btn) {
    var target = doc.getElementById(btn.getAttribute("data-copy") || "");
    if (!target) { btn.hidden = true; return; }
    var text = target.textContent;
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(function () { flash(btn, "Copied"); }, function () { copyFallback(btn, text); });
    } else {
      copyFallback(btn, text);
    }
  }

  /* ----- leaderboard ----- */
  function createBoard(list) {
    var plot = doc.getElementById("area");
    var rows = $$("[data-rec]", list);
    var state = fresh();

    function fresh() { return { platform: "all", verdict: "all", engine: "", query: "", ram: 0 }; }

    function syncSeg(key) {
      var seg = doc.querySelector('[data-seg="' + key + '"]');
      if (!seg) { return; }
      $$("button", seg).forEach(function (btn) {
        btn.setAttribute("aria-pressed", String(btn.getAttribute("data-v") === String(state[key])));
      });
    }

    function setOpen(el, open) {
      if (open) { el.setAttribute("data-open", ""); } else { el.removeAttribute("data-open"); }
      var toggle = $("[data-toggle]", el);
      if (toggle) { toggle.setAttribute("aria-expanded", String(open)); }
    }

    /* A label that would run into an earlier label, the dashed line or the centre note is hidden; its
       point stays and the table row right below carries the same figures.  The stylesheet already keeps
       the labels apart, so this only guards unusual data or widths.  A label hidden this way is let back
       in on the next pass, so a momentary narrow viewport never loses it for good; the filters own
       `hidden` for every label that is not plotted.  The story pair's labels are placed first, so where
       a third label runs into one of them at a narrow width, the third hides (its point may then sit
       under the pair's label) and both builds of the pair stay named.  A filter that drops either build
       hides the pair's line and note, and with them the priority. */
    function clearLabelCollisions() {
      if (!plot) { return; }
      var kept = [];
      $$(".lbl[data-collision]", plot).forEach(function (label) { label.hidden = false; });
      $$(".drop, .same", plot).forEach(function (el) { if (!el.hidden) { kept.push(el.getBoundingClientRect()); } });
      var pair = [], first = [], rest = [];
      $$("[data-pair]", plot).forEach(function (el) {
        if (!el.hidden) { pair = pair.concat(el.getAttribute("data-pair").split(" ")); }
      });
      $$(".lbl", plot).forEach(function (label) {
        (pair.indexOf(label.getAttribute("data-slug")) !== -1 ? first : rest).push(label);
      });
      first.concat(rest).forEach(function (label) {
        label.removeAttribute("data-collision");
        if (label.hidden) { return; }
        var box = label.getBoundingClientRect();
        var hit = kept.some(function (other) {
          return box.left < other.right && other.left < box.right && box.top < other.bottom && other.top < box.bottom;
        });
        if (hit) { label.setAttribute("data-collision", ""); } else { kept.push(box); }
      });
      $$("[data-collision]", plot).forEach(function (label) { label.hidden = true; });
    }

    function syncPlot(visible) {
      if (!plot) { return; }
      var shown = {};
      visible.forEach(function (slug) { shown[slug] = true; });
      $$("[data-slug]", plot).forEach(function (el) {
        var shownHere = !!shown[el.getAttribute("data-slug")];
        el.hidden = !shownHere;
        if (!shownHere) { el.removeAttribute("data-collision"); }  // only the collision guard may un-hide a label
      });
      $$("[data-pair]", plot).forEach(function (el) {
        var pair = el.getAttribute("data-pair").split(" ");
        el.hidden = !(shown[pair[0]] && shown[pair[1]]);
      });
      var none = $(".none", plot);
      if (none) { none.hidden = visible.length > 0; }
      clearLabelCollisions();
    }

    function apply() {
      var needle = state.query.trim().toLowerCase();
      var limit = state.ram * FIT_RATIO;
      var visible = [], fit = 0;
      rows.forEach(function (el) {
        var ok = (state.platform === "all" || el.getAttribute("data-platform") === state.platform) &&
                 (state.verdict === "all" || el.getAttribute("data-verdict") === state.verdict) &&
                 (!state.engine || el.getAttribute("data-engine") === state.engine) &&
                 (!needle || (el.getAttribute("data-search") || "").indexOf(needle) !== -1);
        var ram = parseFloat(el.getAttribute("data-ram")), known = !isNaN(ram);
        var fits = known && ram <= limit;
        el.hidden = !ok;
        el.classList.toggle("fits", state.ram > 0 && fits);
        el.classList.toggle("nofit", state.ram > 0 && known && !fits);
        $$("[data-fit]", el).forEach(function (flag) {
          flag.textContent = !state.ram ? "" : !known ? "RAM n/a" : fits ? "Fits" : "Too big";
        });
        if (!ok) { setOpen(el, false); } else { visible.push(el.getAttribute("data-rec")); if (state.ram && fits) { fit += 1; } }
      });
      $$(".grp", list).forEach(function (group) {
        group.hidden = !$$("[data-rec]", group).some(function (el) { return !el.hidden; });
      });
      var filtered = state.platform !== "all" || state.verdict !== "all" || !!state.engine || !!needle;
      var text = !rows.length ? "No records" : filtered ? visible.length + " of " + rows.length + " records" : rows.length + " records";
      if (state.ram && rows.length) {
        text += ". " + (fit || "None") + (fit === 1 ? " fits " : " fit ") + state.ram + " GB (limit " + limit.toFixed(2) + " GiB)";
      }
      var status = doc.getElementById("status");
      if (status) { status.textContent = text; }
      $$("[data-reset]").forEach(function (btn) { btn.hidden = !(filtered || state.ram > 0); });
      var empty = doc.getElementById("empty");
      if (empty) { empty.hidden = visible.length > 0; }
      var count = (state.platform !== "all" ? 1 : 0) + (state.verdict !== "all" ? 1 : 0) + (state.engine ? 1 : 0) + (state.ram > 0 ? 1 : 0);
      $$("[data-count]").forEach(function (el) { el.textContent = count ? "(" + count + ")" : ""; });
      syncPlot(visible);
    }

    function reset() {
      state = fresh();
      syncSeg("platform");
      syncSeg("verdict");
      syncSeg("ram");
      var engine = doc.getElementById("engine");
      if (engine) { engine.value = ""; }
      var search = doc.getElementById("search");
      if (search) { search.value = ""; search.focus(); }
      apply();
    }

    function click(target, btn) {
      if (btn) {
        var seg = btn.closest("[data-seg]");
        if (seg) {
          if (btn.disabled) { return; }
          var key = seg.getAttribute("data-seg");
          state[key] = key === "ram" ? Number(btn.getAttribute("data-v")) : btn.getAttribute("data-v");
          syncSeg(key);
          apply();
          return;
        }
        if (btn.hasAttribute("data-toggle")) {
          var rec = btn.closest("[data-rec]");
          if (rec) { setOpen(rec, !rec.hasAttribute("data-open")); }
          return;
        }
        if (btn.hasAttribute("data-reset")) { reset(); return; }
        if (btn.hasAttribute("data-more")) {
          var bar = btn.closest("[data-bar]"), on = !bar.hasAttribute("data-open");
          if (on) { bar.setAttribute("data-open", ""); } else { bar.removeAttribute("data-open"); }
          btn.setAttribute("aria-expanded", String(on));
          return;
        }
      }
      /* The whole row is a pointer shortcut. Keyboard users have the button. */
      var hit = target.closest("[data-hit]");
      if (hit && !target.closest("a, button, input, select, label") && !String(window.getSelection ? window.getSelection() : "")) {
        var el = hit.closest("[data-rec]");
        if (el) { setOpen(el, !el.hasAttribute("data-open")); }
      }
    }

    function openFromHash() {
      var id = "";
      try { id = decodeURIComponent(window.location.hash.slice(1)); } catch (err) { id = ""; }
      var el = id && doc.getElementById(id);
      if (el && el.hasAttribute("data-rec")) { setOpen(el, true); }
    }

    var engineSelect = doc.getElementById("engine");
    if (engineSelect) { engineSelect.addEventListener("change", function () { state.engine = engineSelect.value; apply(); }); }
    var searchInput = doc.getElementById("search");
    if (searchInput) { searchInput.addEventListener("input", function () { state.query = searchInput.value; apply(); }); }
    window.addEventListener("hashchange", openFromHash);
    var relayout = window.requestAnimationFrame || function (fn) { fn(); };
    window.addEventListener("resize", function () { relayout(clearLabelCollisions); });

    return { click: click, apply: apply, openFromHash: openFromHash };
  }

  var list = doc.getElementById("list");
  var board = list ? createBoard(list) : null;

  doc.addEventListener("click", function (ev) {
    var target = ev.target;
    if (!(target && target.closest)) { return; }
    var btn = target.closest("button");
    if (btn && btn.id === "theme") { setTheme(isDark() ? "light" : "dark"); return; }
    if (btn && btn.hasAttribute("data-copy")) { copy(btn); return; }
    if (board) { board.click(target, btn); }
  });
  $$("[data-copy]").forEach(function (btn) {
    if (!doc.getElementById(btn.getAttribute("data-copy") || "")) { btn.hidden = true; }
  });

  if (board) {
    board.apply();
    board.openFromHash();
  }
})();
