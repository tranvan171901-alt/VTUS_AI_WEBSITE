from __future__ import annotations

from collections.abc import Callable

import streamlit as st

_SPLITTER_CSS = """
.vtus-splitter-mount {
  display: none;
  height: 0;
  margin: 0;
  padding: 0;
}

body.vtus-resizing,
body.vtus-resizing * {
  cursor: col-resize !important;
  user-select: none !important;
}

body.vtus-resizing iframe {
  pointer-events: none !important;
}

.vtus-splitter-handle {
  position: absolute;
  top: 0;
  bottom: 0;
  width: 14px;
  z-index: 25;
  cursor: col-resize;
  display: flex;
  align-items: center;
  justify-content: center;
  user-select: none;
  touch-action: none;
  outline: none;
}

.vtus-splitter-line {
  width: 2px;
  height: 100%;
  border-radius: 999px;
  background: var(--st-border-color, #d1d5db);
  transition: background-color 0.15s ease, width 0.15s ease, box-shadow 0.15s ease;
}

.vtus-splitter-grip {
  position: absolute;
  width: 10px;
  height: 46px;
  border-radius: 999px;
  background: var(--st-secondary-background-color, #f4f5f8);
  border: 1px solid var(--st-border-color, #d1d5db);
  box-shadow: 0 2px 6px rgba(15, 23, 42, 0.1);
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 3px;
  transition: border-color 0.15s ease, background-color 0.15s ease, transform 0.15s ease;
}

.vtus-splitter-grip span {
  width: 3px;
  height: 3px;
  border-radius: 50%;
  background: var(--st-gray-color, #6b7280);
  transition: background-color 0.15s ease;
}

.vtus-splitter-badge {
  position: absolute;
  top: 12px;
  left: 50%;
  transform: translateX(-50%);
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  white-space: nowrap;
  background: var(--st-primary-color, #4f46e5);
  color: #ffffff;
  box-shadow: 0 4px 12px rgba(15, 23, 42, 0.18);
  opacity: 0;
  pointer-events: none;
  transition: opacity 0.15s ease;
}

.vtus-splitter-handle:hover .vtus-splitter-line,
.vtus-splitter-handle:focus-visible .vtus-splitter-line,
.vtus-splitter-handle.is-dragging .vtus-splitter-line {
  width: 3px;
  background: var(--st-primary-color, #4f46e5);
}

.vtus-splitter-handle:hover .vtus-splitter-grip,
.vtus-splitter-handle:focus-visible .vtus-splitter-grip,
.vtus-splitter-handle.is-dragging .vtus-splitter-grip {
  border-color: var(--st-primary-color, #4f46e5);
  transform: scale(1.06);
}

.vtus-splitter-handle:hover .vtus-splitter-grip span,
.vtus-splitter-handle:focus-visible .vtus-splitter-grip span,
.vtus-splitter-handle.is-dragging .vtus-splitter-grip span {
  background: var(--st-primary-color, #4f46e5);
}

.vtus-splitter-handle.is-dragging .vtus-splitter-badge,
.vtus-splitter-handle:focus-visible .vtus-splitter-badge {
  opacity: 1;
}

@media (max-width: 768px) {
  .vtus-splitter-handle {
    display: none;
  }
}
"""

_SPLITTER_JS = """
const INSTANCE_STATE = new WeakMap();

export default function (component) {
  const { data, parentElement, setStateValue } = component;
  const minPct = Number(data?.min_pct ?? 25);
  const maxPct = Number(data?.max_pct ?? 75);
  const clampPct = (val) => Math.max(minPct, Math.min(maxPct, Math.round(val)));

  let state = INSTANCE_STATE.get(parentElement);
  if (!state) {
    state = {
      dragging: false,
      currentPct: clampPct(Number(data?.left_pct ?? 52)),
      rafId: 0,
    };
    INSTANCE_STATE.set(parentElement, state);
  }

  if (!state.dragging && typeof data?.left_pct === "number") {
    state.currentPct = clampPct(data.left_pct);
  }

  const findLayoutTargets = () => {
    const splitRoot = parentElement.closest(".st-key-vtus_split_root");
    if (!splitRoot) return null;
    const colsWrap = splitRoot.querySelector(".st-key-vtus_split_cols");
    const hBlock = (colsWrap || splitRoot).querySelector('[data-testid="stHorizontalBlock"]');
    if (!hBlock) return null;
    const cols = Array.from(hBlock.children).filter(
      (el) => el.getAttribute("data-testid") === "stColumn"
    );
    if (cols.length < 2) return null;
    return { hBlock, leftCol: cols[0], rightCol: cols[1] };
  };

  const applyWidths = (targets, pct) => {
    const { hBlock, leftCol, rightCol } = targets;
    hBlock.style.position = "relative";
    hBlock.style.gap = "16px";
    hBlock.style.alignItems = "stretch";

    const leftExpr = `calc(${pct}% - 8px)`;
    const rightExpr = `calc(${100 - pct}% - 8px)`;

    leftCol.style.flex = `0 0 ${leftExpr}`;
    leftCol.style.width = leftExpr;
    leftCol.style.maxWidth = leftExpr;
    leftCol.style.minWidth = "260px";

    rightCol.style.flex = `1 1 ${rightExpr}`;
    rightCol.style.width = rightExpr;
    rightCol.style.maxWidth = rightExpr;
    rightCol.style.minWidth = "260px";

    const handle = hBlock.querySelector(".vtus-splitter-handle");
    if (handle) {
      handle.style.left = `calc(${pct}% - 7px)`;
      handle.setAttribute("aria-valuenow", String(pct));
      const badge = handle.querySelector(".vtus-splitter-badge");
      if (badge) {
        badge.textContent = `${pct}% · ${100 - pct}%`;
      }
    }
  };

  const attachHandle = (targets) => {
    const { hBlock } = targets;
    let handle = hBlock.querySelector(".vtus-splitter-handle");
    if (!handle) {
      handle = document.createElement("div");
      handle.className = "vtus-splitter-handle";
      handle.setAttribute("role", "separator");
      handle.setAttribute("aria-orientation", "vertical");
      handle.setAttribute(
        "aria-label",
        "Kéo sang trái hoặc phải để thay đổi kích thước khung Chat và Word"
      );
      handle.setAttribute("aria-valuemin", String(minPct));
      handle.setAttribute("aria-valuemax", String(maxPct));
      handle.tabIndex = 0;
      handle.title = "Kéo để đổi kích thước (nhấp đúp đặt lại 50/50)";
      handle.innerHTML =
        '<div class="vtus-splitter-line"></div>' +
        '<div class="vtus-splitter-grip"><span></span><span></span><span></span></div>' +
        '<div class="vtus-splitter-badge"></div>';
      hBlock.appendChild(handle);
    }

    handle.onpointerdown = (e) => {
      if (e.button !== 0 && e.pointerType === "mouse") return;
      e.preventDefault();
      e.stopPropagation();
      state.dragging = true;
      state.startPct = state.currentPct;
      handle.classList.add("is-dragging");
      document.body.classList.add("vtus-resizing");
      try {
        handle.setPointerCapture(e.pointerId);
      } catch (_) {}
    };

    handle.onpointermove = (e) => {
      if (!state.dragging) return;
      const latestTargets = findLayoutTargets();
      if (!latestTargets) return;
      const rect = latestTargets.hBlock.getBoundingClientRect();
      if (!rect.width) return;
      const rawPct = ((e.clientX - rect.left) / rect.width) * 100;
      const nextPct = clampPct(rawPct);
      if (nextPct !== state.currentPct) {
        state.currentPct = nextPct;
        applyWidths(latestTargets, nextPct);
      }
    };

    const finishDrag = (e) => {
      if (!state.dragging) return;
      state.dragging = false;
      handle.classList.remove("is-dragging");
      document.body.classList.remove("vtus-resizing");
      try {
        if (handle.hasPointerCapture(e.pointerId)) {
          handle.releasePointerCapture(e.pointerId);
        }
      } catch (_) {}
      setStateValue("left_pct", state.currentPct);
    };

    handle.onpointerup = finishDrag;
    handle.onpointercancel = finishDrag;

    handle.ondblclick = (e) => {
      e.preventDefault();
      state.currentPct = 50;
      const latestTargets = findLayoutTargets();
      if (latestTargets) applyWidths(latestTargets, 50);
      setStateValue("left_pct", 50);
    };

    handle.onkeydown = (e) => {
      let next = null;
      if (e.key === "ArrowLeft") next = clampPct(state.currentPct - 2);
      else if (e.key === "ArrowRight") next = clampPct(state.currentPct + 2);
      else if (e.key === "Home") next = minPct;
      else if (e.key === "End") next = maxPct;
      if (next !== null && next !== state.currentPct) {
        e.preventDefault();
        state.currentPct = next;
        const latestTargets = findLayoutTargets();
        if (latestTargets) applyWidths(latestTargets, next);
        setStateValue("left_pct", next);
      }
    };
  };

  const sync = () => {
    const targets = findLayoutTargets();
    if (!targets) return false;
    attachHandle(targets);
    applyWidths(targets, state.currentPct);
    return true;
  };

  if (!sync()) {
    state.rafId = window.requestAnimationFrame(() => {
      sync();
    });
  }

  return () => {
    if (state.rafId) window.cancelAnimationFrame(state.rafId);
    document.body.classList.remove("vtus-resizing");
  };
}
"""

_SPLITTER_COMPONENT = st.components.v2.component(
    "vtus_split_pane_resizer",
    html="<div class='vtus-splitter-mount'></div>",
    css=_SPLITTER_CSS,
    js=_SPLITTER_JS,
    isolate_styles=False,
)


def render_splitter_controller(
    *,
    left_pct: int = 52,
    min_pct: int = 25,
    max_pct: int = 75,
    key: str = "vtus_splitter",
    on_left_pct_change: Callable[[], None] | None = None,
) -> int:
    """Gắn thanh kéo dọc giữa cột Chat (trái) và cột Word (phải), trả về % chiều rộng hiện tại."""
    if on_left_pct_change is None:
        on_left_pct_change = lambda: None

    res = _SPLITTER_COMPONENT(
        data={
            "left_pct": max(min_pct, min(max_pct, int(left_pct))),
            "min_pct": int(min_pct),
            "max_pct": int(max_pct),
        },
        key=key,
        on_left_pct_change=on_left_pct_change,
    )
    raw = getattr(res, "left_pct", None)
    if isinstance(raw, (int, float)):
        return max(min_pct, min(max_pct, int(raw)))
    return max(min_pct, min(max_pct, int(left_pct)))
