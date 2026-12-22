/* Local Tool Bench: progressive enhancement for the leaderboard.
   Vanilla JS, no dependencies. The page is fully readable without this file. */
(function () {
  "use strict";

  var doc = document;
  var table = doc.getElementById("leaderboard-table");
  if (!table) { return; }

  var FIT_RATIO = 0.78;
  var state = { platform: "all", verdict: "all", engine: "", query: "", ram: 0 };
  var rows = toArray(table.querySelectorAll("tbody tr.row-main[data-slug]"));

  function toArray(list) { return Array.prototype.slice.call(list); }
  function matches(el, selector) { return !!(el && el.matches && el.matches(selector)); }
  function closest(el, selector) {
    while (el && el.nodeType === 1) {
      if (matches(el, selector)) { return el; }
      el = el.parentNode;
    }
    return null;
  }
  function detailOf(row) {
    var next = row.nextElementSibling;
    return matches(next, "tr.row-detail") ? next : null;
  }

  /* ----- filters ----- */
  function syncPills(group, attr, value) {
    if (!group) { return; }
    toArray(group.querySelectorAll("[" + attr + "]")).forEach(function (btn) {
      btn.setAttribute("aria-pressed", btn.getAttribute(attr) === value ? "true" : "false");
    });
  }

  function isFiltered() {
    return state.platform !== "all" || state.verdict !== "all" || !!state.engine || !!state.query.trim();
  }

  function updateStatus(shown) {
    var status = doc.getElementById("filter-status");
    if (status) {
      status.textContent = shown === rows.length
        ? "Showing all " + rows.length + " model" + (rows.length === 1 ? "" : "s")
        : "Showing " + shown + " of " + rows.length + " models";
    }
    toArray(doc.querySelectorAll(".reset-filters")).forEach(function (btn) { btn.hidden = !isFiltered(); });
    var empty = doc.getElementById("empty-state");
    if (empty && rows.length) { empty.hidden = shown !== 0; }
  }

  function applyFit() {
    var limit = state.ram > 0 ? state.ram * FIT_RATIO : 0;
    var fit = 0;
    var known = 0;
    rows.forEach(function (row) {
      var ram = parseFloat(row.getAttribute("data-ram"));
      var has = !isNaN(ram);
      var visible = !row.hidden;
      var fits = state.ram === 0 || (has && ram <= limit);
      row.classList.toggle("fits", state.ram > 0 && fits);
      row.classList.toggle("no-fit", state.ram > 0 && has && !fits);
      // Mirror onto the card wrapper so stacked cards (mobile) tint as a whole.
      if (matches(row.parentNode, "tbody.model")) {
        row.parentNode.classList.toggle("fits", state.ram > 0 && fits);
        row.parentNode.classList.toggle("no-fit", state.ram > 0 && has && !fits);
      }
      toArray(row.querySelectorAll(".fit-chip")).forEach(function (chip) {
        chip.hidden = !(state.ram > 0 && fits);
      });
      if (visible && has) { known += 1; }
      if (visible && state.ram > 0 && fits) { fit += 1; }
    });
    var status = doc.getElementById("fit-status");
    if (status) {
      status.textContent = state.ram === 0
        ? (rows.length ? "Pick a RAM size to highlight the models that fit and run." : "")
        : fit + " of " + known + " model" + (known === 1 ? "" : "s") + (fit === 1 ? " fits" : " fit") + " in " + state.ram +
          " GB (ram_gib <= " + limit.toFixed(2) + ")";
    }
  }

  function apply() {
    var query = state.query.trim().toLowerCase();
    var shown = 0;
    rows.forEach(function (row) {
      var ok = true;
      if (state.platform !== "all" && row.getAttribute("data-platform") !== state.platform) { ok = false; }
      if (state.verdict !== "all" && row.getAttribute("data-verdict") !== state.verdict) { ok = false; }
      if (state.engine && row.getAttribute("data-engine") !== state.engine) { ok = false; }
      if (query && (row.getAttribute("data-search") || "").indexOf(query) === -1) { ok = false; }
      row.hidden = !ok;
      if (!ok) {
        var detail = detailOf(row);
        if (detail) { detail.hidden = true; }
        var btn = row.querySelector("button.expand");
        if (btn) { setExpand(btn, false); }
      }
      if (ok) { shown += 1; }
    });
    updateStatus(shown);
    applyFit();
  }

  function reset() {
    state = { platform: "all", verdict: "all", engine: "", query: "", ram: 0 };
    syncPills(doc.getElementById("platform-pills"), "data-platform", "all");
    syncPills(doc.getElementById("verdict-pills"), "data-verdict", "all");
    syncPills(doc.getElementById("ram-pills"), "data-ram", "0");
    var engine = doc.getElementById("engine");
    if (engine) { engine.value = ""; }
    var search = doc.getElementById("search");
    if (search) { search.value = ""; }
    apply();
  }

  function wirePillGroup(id, attr, onPick) {
    var group = doc.getElementById(id);
    if (!group) { return; }
    group.addEventListener("click", function (ev) {
      var btn = closest(ev.target, "[" + attr + "]");
      if (!btn || btn.disabled) { return; }
      onPick(btn.getAttribute(attr));
      syncPills(group, attr, btn.getAttribute(attr));
      apply();
    });
  }
  wirePillGroup("platform-pills", "data-platform", function (value) { state.platform = value; });
  wirePillGroup("verdict-pills", "data-verdict", function (value) { state.verdict = value; });
  wirePillGroup("ram-pills", "data-ram", function (value) { state.ram = parseFloat(value) || 0; });

  var engineSelect = doc.getElementById("engine");
  if (engineSelect) {
    engineSelect.addEventListener("change", function () { state.engine = engineSelect.value; apply(); });
  }
  var searchInput = doc.getElementById("search");
  if (searchInput) {
    searchInput.addEventListener("input", function () { state.query = searchInput.value; apply(); });
  }
  toArray(doc.querySelectorAll(".reset-filters")).forEach(function (btn) {
    btn.addEventListener("click", reset);
  });

  /* ----- expand / collapse ----- */
  function setExpand(btn, open) {
    btn.setAttribute("aria-expanded", open ? "true" : "false");
    var label = btn.querySelector(".expand-label");
    if (label) { label.textContent = open ? "Collapse" : "Expand"; }
  }
  table.addEventListener("click", function (ev) {
    var btn = closest(ev.target, "button.expand");
    if (!btn) { return; }
    var row = closest(btn, "tr.row-main");
    var detail = row ? detailOf(row) : null;
    if (!detail) { btn.hidden = true; return; }
    var open = btn.getAttribute("aria-expanded") === "true";
    setExpand(btn, !open);
    detail.hidden = open;
  });

  /* ----- copy command ----- */
  toArray(doc.querySelectorAll("[data-copy-target]")).forEach(function (btn) {
    var target = doc.getElementById(btn.getAttribute("data-copy-target") || "");
    var label = btn.querySelector(".copy-label") || btn;
    var original = label.textContent;
    var timer = null;
    if (!target || !label.textContent.trim()) { btn.hidden = true; return; }
    function flash(text) {
      label.textContent = text;
      if (timer) { window.clearTimeout(timer); }
      timer = window.setTimeout(function () { label.textContent = original; }, 1800);
    }
    function selectFallback() {
      try {
        var range = doc.createRange();
        range.selectNodeContents(target);
        var selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        flash("Select and copy");
      } catch (err) { flash("Copy failed"); }
    }
    btn.addEventListener("click", function () {
      var text = target.textContent;
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(function () { flash("Copied"); }, selectFallback);
      } else {
        selectFallback();
      }
    });
  });

  apply();
})();
