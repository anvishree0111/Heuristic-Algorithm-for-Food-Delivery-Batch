"""Streamlit frontend for the Smart Food Delivery Batch Planner."""

from __future__ import annotations

import math
from typing import Mapping

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle, Wedge
import streamlit as st

from astar import plan_delivery


DEFAULT_LOCATIONS: dict[str, tuple[float, float]] = {
    "R": (2.0, 4.0),
    "A": (2.0, 8.0),
    "B": (6.0, 8.0),
    "C": (9.0, 5.0),
    "D": (8.0, 1.0),
    "E": (4.0, 1.0),
}

LOCATION_DESCRIPTIONS = {
    "R": "Restaurant",
    "A": "Customer A",
    "B": "Customer B",
    "C": "Customer C",
    "D": "Customer D",
    "E": "Customer E",
}


def _initialise_state() -> None:
    """Create the small amount of state needed by the playback controls."""

    if "submitted_locations" not in st.session_state:
        st.session_state.submitted_locations = None
    if "route" not in st.session_state:
        st.session_state.route = None
    if "total_distance" not in st.session_state:
        st.session_state.total_distance = None
    if "history" not in st.session_state:
        st.session_state.history = []
    if "step_index" not in st.session_state:
        st.session_state.step_index = 0


def _read_coordinate_inputs() -> dict[str, tuple[float, float]]:
    """Read the six coordinate pairs from the submitted Streamlit form."""

    locations: dict[str, tuple[float, float]] = {}
    labels = list(DEFAULT_LOCATIONS)

    for row_start in range(0, len(labels), 3):
        input_columns = st.columns(3)
        for column_index, label in enumerate(labels[row_start : row_start + 3]):
            with input_columns[column_index]:
                st.markdown(f"**{label} — {LOCATION_DESCRIPTIONS[label]}**")
                x_value = st.number_input(
                    "X coordinate",
                    value=DEFAULT_LOCATIONS[label][0],
                    step=0.5,
                    format="%.3f",
                    key=f"{label}_x",
                )
                y_value = st.number_input(
                    "Y coordinate",
                    value=DEFAULT_LOCATIONS[label][1],
                    step=0.5,
                    format="%.3f",
                    key=f"{label}_y",
                )
                locations[label] = (float(x_value), float(y_value))

    return locations


def _validate_locations(locations: Mapping[str, tuple[float, float]]) -> None:
    """Reject non-finite values before they reach the A* implementation."""

    for label, coordinate in locations.items():
        if len(coordinate) != 2 or any(not math.isfinite(value) for value in coordinate):
            raise ValueError(
                f"{label} must have two finite coordinate values. "
                "Please enter ordinary numbers, not NaN or infinity."
            )


def _format_location_list(locations: frozenset[str] | set[str]) -> str:
    """Return visited customers in a stable, presentation-friendly order."""

    ordered = [label for label in "ABCDE" if label in locations]
    return ", ".join(ordered) if ordered else "None"


def _plot_delivery_map(
    locations: Mapping[str, tuple[float, float]],
    final_route: list[str] | None,
    current_step: Mapping[str, object] | None,
) -> plt.Figure:
    """Draw the submitted locations, route playback, and a lightweight city map."""

    all_x = [coordinate[0] for coordinate in locations.values()]
    all_y = [coordinate[1] for coordinate in locations.values()]
    x_span = max(max(all_x) - min(all_x), 1.0)
    y_span = max(max(all_y) - min(all_y), 1.0)
    x_min = min(all_x) - 0.12 * x_span
    x_max = max(all_x) + 0.12 * x_span
    y_min = min(all_y) - 0.16 * y_span
    y_max = max(all_y) + 0.16 * y_span
    x_span = x_max - x_min
    y_span = y_max - y_min

    figure, axis = plt.subplots(figsize=(9, 6))
    axis.set_facecolor("#e6eaee")
    axis.set_xlim(x_min, x_max)
    axis.set_ylim(y_min, y_max)
    axis.set_aspect("equal", adjustable="box")
    axis.set_title("Delivery Map and A* Search Playback", pad=12, color="#263238")
    axis.set_xlabel("X coordinate")
    axis.set_ylabel("Y coordinate")
    axis.grid(True, linestyle="--", linewidth=0.55, color="white", alpha=0.75, zorder=0)
    axis.set_axisbelow(True)

    # Decorative roads and buildings are drawn in the same coordinate system as
    # the submitted locations, but never participate in route calculations.
    road_width = min(x_span, y_span) * 0.095
    road_color = "#69747d"
    lane_color = "#f8fafb"
    road_xs = [x_min + x_span * fraction for fraction in (0.16, 0.43, 0.70, 0.91)]
    road_ys = [y_min + y_span * fraction for fraction in (0.17, 0.43, 0.69, 0.90)]

    for road_x in road_xs:
        axis.add_patch(
            Rectangle(
                (road_x - road_width / 2, y_min),
                road_width,
                y_span,
                facecolor=road_color,
                edgecolor="none",
                alpha=0.92,
                zorder=0.8,
            )
        )
        axis.plot(
            [road_x, road_x],
            [y_min, y_max],
            color=lane_color,
            linewidth=1.0,
            linestyle=(0, (5, 5)),
            alpha=0.9,
            zorder=1.0,
        )

    for road_y in road_ys:
        axis.add_patch(
            Rectangle(
                (x_min, road_y - road_width / 2),
                x_span,
                road_width,
                facecolor=road_color,
                edgecolor="none",
                alpha=0.92,
                zorder=0.8,
            )
        )
        axis.plot(
            [x_min, x_max],
            [road_y, road_y],
            color=lane_color,
            linewidth=1.0,
            linestyle=(0, (5, 5)),
            alpha=0.9,
            zorder=1.0,
        )

    # Simple building blocks sit between the roads to evoke the reference map.
    building_colors = ("#c8cdd2", "#d1d5d9", "#bcc3c9", "#d8dce0")
    for column in range(5):
        for row in range(5):
            center_x = x_min + x_span * (column + 0.5) / 5
            center_y = y_min + y_span * (row + 0.5) / 5
            if any(abs(center_x - road_x) < road_width * 0.95 for road_x in road_xs):
                continue
            if any(abs(center_y - road_y) < road_width * 0.95 for road_y in road_ys):
                continue
            width = x_span * 0.13
            height = y_span * 0.13
            color = building_colors[(column + row) % len(building_colors)]
            axis.add_patch(
                FancyBboxPatch(
                    (center_x - width / 2, center_y - height / 2),
                    width,
                    height,
                    boxstyle="round,pad=0.01,rounding_size=0.025",
                    facecolor=color,
                    edgecolor="#aeb6bd",
                    linewidth=0.7,
                    alpha=0.86,
                    zorder=1.1,
                )
            )
            axis.add_patch(
                Rectangle(
                    (center_x - width * 0.30, center_y - height * 0.27),
                    width * 0.22,
                    height * 0.54,
                    facecolor="#aeb7c0",
                    edgecolor="none",
                    alpha=0.7,
                    zorder=1.2,
                )
            )
            axis.add_patch(
                Rectangle(
                    (center_x + width * 0.05, center_y - height * 0.25),
                    width * 0.22,
                    height * 0.50,
                    facecolor="#b7bec6",
                    edgecolor="none",
                    alpha=0.7,
                    zorder=1.2,
                )
            )

    # A few minimal trees add the green accents visible in the reference image.
    tree_positions = (
        (0.07, 0.80),
        (0.22, 0.38),
        (0.34, 0.76),
        (0.56, 0.29),
        (0.72, 0.78),
        (0.86, 0.48),
        (0.91, 0.82),
        (0.17, 0.08),
    )
    tree_radius = min(x_span, y_span) * 0.025
    for fraction_x, fraction_y in tree_positions:
        tree_x = x_min + x_span * fraction_x
        tree_y = y_min + y_span * fraction_y
        axis.plot(
            [tree_x, tree_x],
            [tree_y - tree_radius * 1.1, tree_y - tree_radius * 0.15],
            color="#795548",
            linewidth=1.4,
            zorder=2.0,
        )
        axis.add_patch(
            Circle(
                (tree_x, tree_y),
                tree_radius,
                facecolor="#4d9a6a",
                edgecolor="#3f8058",
                linewidth=0.6,
                alpha=0.95,
                zorder=2.1,
            )
        )

    def _add_route_arrows(route: list[str], color: str, linewidth: float, zorder: float) -> None:
        for start, end in zip(route, route[1:]):
            start_x, start_y = locations[start]
            end_x, end_y = locations[end]
            arrow_start = 0.52
            arrow_end = 0.72
            axis.annotate(
                "",
                xy=(
                    start_x + (end_x - start_x) * arrow_end,
                    start_y + (end_y - start_y) * arrow_end,
                ),
                xytext=(
                    start_x + (end_x - start_x) * arrow_start,
                    start_y + (end_y - start_y) * arrow_start,
                ),
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": color,
                    "linewidth": linewidth,
                    "mutation_scale": 10,
                },
                zorder=zorder,
            )

    # Keep the optimal route visible during search playback.  A white underlay
    # keeps the blue route legible over roads, buildings, and node icons.
    if final_route:
        final_x = [locations[label][0] for label in final_route]
        final_y = [locations[label][1] for label in final_route]
        axis.plot(
            final_x,
            final_y,
            color="white",
            linewidth=5.5,
            linestyle=(0, (5, 4)),
            alpha=0.92,
            zorder=3.0,
        )
        axis.plot(
            final_x,
            final_y,
            color="#1264e8",
            linewidth=2.6,
            linestyle=(0, (5, 4)),
            zorder=3.2,
        )
        _add_route_arrows(final_route, "#1264e8", 1.5, 3.5)

    visited = set(current_step["visited"]) if current_step else set()
    partial_path = list(current_step["path"]) if current_step else []
    current_label = str(current_step["current"]) if current_step else None

    if len(partial_path) >= 2:
        partial_x = [locations[label][0] for label in partial_path]
        partial_y = [locations[label][1] for label in partial_path]
        axis.plot(
            partial_x,
            partial_y,
            color="#ff9f1c",
            linewidth=3.0,
            linestyle="-",
            alpha=0.95,
            zorder=4.0,
        )
        _add_route_arrows(partial_path, "#ff9f1c", 1.8, 4.2)

    def _draw_customer_avatar(x_value: float, y_value: float, accent: str) -> None:
        icon_radius = min(x_span, y_span) * 0.038
        axis.add_patch(
            Circle(
                (x_value, y_value),
                icon_radius * 1.16,
                facecolor="white",
                edgecolor=accent,
                linewidth=2.0,
                zorder=6.0,
            )
        )
        axis.add_patch(
            Wedge(
                (x_value, y_value - icon_radius * 0.12),
                icon_radius * 0.84,
                200,
                340,
                facecolor="#3b82c4",
                edgecolor="none",
                zorder=6.2,
            )
        )
        axis.add_patch(
            Circle(
                (x_value, y_value + icon_radius * 0.24),
                icon_radius * 0.42,
                facecolor="#f4b183",
                edgecolor="#8d5524",
                linewidth=0.45,
                zorder=6.4,
            )
        )
        axis.add_patch(
            Wedge(
                (x_value, y_value + icon_radius * 0.34),
                icon_radius * 0.43,
                20,
                160,
                facecolor="#4a2c20",
                edgecolor="none",
                zorder=6.6,
            )
        )
        axis.plot(
            [x_value - icon_radius * 0.15, x_value + icon_radius * 0.15],
            [y_value + icon_radius * 0.08, y_value + icon_radius * 0.08],
            color="#5d4037",
            linewidth=0.55,
            zorder=6.7,
        )

    def _draw_restaurant(x_value: float, y_value: float) -> None:
        icon_unit = min(x_span, y_span)
        width = icon_unit * 0.16
        height = icon_unit * 0.105
        axis.add_patch(
            FancyBboxPatch(
                (x_value - width / 2, y_value - height * 0.42),
                width,
                height,
                boxstyle="round,pad=0.01,rounding_size=0.02",
                facecolor="#fff8ed",
                edgecolor="#9b6b43",
                linewidth=1.0,
                zorder=6.0,
            )
        )
        awning_height = height * 0.34
        awning_y = y_value + height * 0.18
        axis.add_patch(
            Polygon(
                [
                    (x_value - width * 0.56, awning_y),
                    (x_value + width * 0.56, awning_y),
                    (x_value + width * 0.47, awning_y - awning_height),
                    (x_value - width * 0.47, awning_y - awning_height),
                ],
                closed=True,
                facecolor="#ef6351",
                edgecolor="#b83b30",
                linewidth=0.7,
                zorder=6.4,
            )
        )
        for stripe in (-0.30, 0.0, 0.30):
            axis.plot(
                [x_value + width * stripe, x_value + width * (stripe + 0.08)],
                [awning_y, awning_y - awning_height],
                color="#fff4e8",
                linewidth=1.0,
                zorder=6.6,
            )
        axis.add_patch(
            Rectangle(
                (x_value - width * 0.30, y_value - height * 0.28),
                width * 0.22,
                height * 0.34,
                facecolor="#71b7d8",
                edgecolor="#477f9b",
                linewidth=0.45,
                zorder=6.5,
            )
        )
        axis.add_patch(
            Rectangle(
                (x_value + width * 0.09, y_value - height * 0.42),
                width * 0.19,
                height * 0.55,
                facecolor="#8d5a3b",
                edgecolor="#65402b",
                linewidth=0.45,
                zorder=6.5,
            )
        )
        axis.text(
            x_value,
            y_value - height * 0.90,
            "RESTAURANT",
            ha="center",
            va="center",
            fontsize=5.3,
            fontweight="bold",
            color="white",
            bbox={"boxstyle": "round,pad=0.22", "fc": "#d95745", "ec": "#a83f32", "lw": 0.55},
            zorder=7.2,
        )

    for label, (x_value, y_value) in locations.items():
        if label == "R":
            _draw_restaurant(x_value, y_value)
            label_color = "#6f2dbd"
            label_offset = (0, -min(x_span, y_span) * 0.145)
        else:
            accent = "#e53935" if label == current_label else "#ee3f4d"
            _draw_customer_avatar(x_value, y_value, accent)
            label_color = "#ef3340"
            label_offset = (0, min(x_span, y_span) * 0.090)
            if label in visited and label != current_label:
                axis.add_patch(
                    Circle(
                        (x_value, y_value),
                        min(x_span, y_span) * 0.050,
                        fill=False,
                        edgecolor="#39a96b",
                        linewidth=1.2,
                        alpha=0.9,
                        zorder=6.8,
                    )
                )

        if label == current_label:
            axis.add_patch(
                Circle(
                    (x_value, y_value),
                    min(x_span, y_span) * 0.064,
                    fill=False,
                    edgecolor="#ff9f1c",
                    linewidth=2.0,
                    alpha=0.95,
                    zorder=7.0,
                )
            )

        axis.annotate(
            label,
            (x_value, y_value),
            xytext=(x_value + label_offset[0], y_value + label_offset[1]),
            textcoords="data",
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            color=label_color,
            bbox={
                "boxstyle": "round,pad=0.22",
                "fc": "white",
                "ec": label_color,
                "lw": 1.0,
                "alpha": 0.98,
            },
            zorder=8.0,
        )

    figure.tight_layout()
    return figure


def _render_search_information(history: list[dict[str, object]], step_index: int) -> None:
    """Render the selected expanded state and explain the A* values."""

    step = history[step_index]
    total_steps = len(history)
    st.subheader("Search Information")
    st.write(f"**Step:** {step_index + 1} of {total_steps} expanded states")
    st.write(f"**Current location:** {step['current']}")
    st.write(f"**Customers visited:** {_format_location_list(step['visited'])}")
    st.write(f"**Current partial route:** {' → '.join(step['path'])}")

    metric_columns = st.columns(3)
    metric_columns[0].metric("g(n) — travelled", f"{float(step['g']):.2f}")
    metric_columns[1].metric("h(n) — estimated remaining", f"{float(step['h']):.2f}")
    metric_columns[2].metric("f(n) = g(n) + h(n)", f"{float(step['f']):.2f}")
    st.caption(
        "g(n) is the distance already travelled. h(n) is an admissible lower-bound "
        "estimate for the distance still needed. f(n) combines both values so A* "
        "expands promising states first."
    )


def main() -> None:
    st.set_page_config(page_title="Smart Food Delivery Batch Planner", layout="wide")
    _initialise_state()

    st.title("Smart Food Delivery Batch Planner")
    st.subheader("Find the shortest delivery route using A* Search.")

    st.header("Configure Delivery Locations")
    st.caption(
        "Enter any finite integer or decimal coordinates. Negative values are valid, "
        "and overlapping locations are allowed; an overlapping connection has zero distance."
    )

    with st.form("location_form"):
        submitted_inputs = _read_coordinate_inputs()
        find_route = st.form_submit_button("Find Optimal Route", type="primary", width="stretch")

    if find_route:
        try:
            _validate_locations(submitted_inputs)
            new_route, new_distance, new_history = plan_delivery(submitted_inputs)
        except (TypeError, ValueError, RuntimeError) as error:
            st.error(f"Could not calculate a route: {error}")
        else:
            st.session_state.submitted_locations = submitted_inputs
            st.session_state.route = new_route
            st.session_state.total_distance = new_distance
            st.session_state.history = new_history
            st.session_state.step_index = 0
            st.success("A* completed. The playback has been reset to the first expanded state.")

    submitted_locations = st.session_state.submitted_locations
    history = st.session_state.history
    route = st.session_state.route

    if submitted_locations is None or not history or route is None:
        st.info(
            "No submitted search yet. Adjust the coordinates if needed, then click "
            "Find Optimal Route to run A*."
        )
        return

    st.caption("The map and results below use the last submitted coordinate configuration.")
    st.header("Delivery Map")

    current_step_index = min(st.session_state.step_index, len(history) - 1)
    st.session_state.step_index = current_step_index
    current_step = history[current_step_index]
    figure = _plot_delivery_map(submitted_locations, route, current_step)
    st.pyplot(figure, clear_figure=False, width="stretch")
    plt.close(figure)

    playback_columns = st.columns(3)
    with playback_columns[0]:
        if st.button("Previous", disabled=current_step_index == 0, width="stretch"):
            st.session_state.step_index = max(0, current_step_index - 1)
            st.rerun()
    with playback_columns[1]:
        if st.button(
            "Next Step",
            disabled=current_step_index == len(history) - 1,
            width="stretch",
        ):
            st.session_state.step_index = min(len(history) - 1, current_step_index + 1)
            st.rerun()
    with playback_columns[2]:
        if st.button("Reset", width="stretch"):
            st.session_state.step_index = 0
            st.rerun()

    _render_search_information(history, current_step_index)

    st.header("Final Results")
    result_columns = st.columns(3)
    result_columns[0].metric("Optimal Delivery Route", " → ".join(route))
    result_columns[1].metric("Total Distance", f"{float(st.session_state.total_distance):.2f}")
    result_columns[2].metric("Expanded Search States", str(len(history)))
    st.info(
        "This simulation uses user-defined 2D coordinates and straight-line distances. "
        "It demonstrates route optimization and does not represent real road-network travel distances."
    )


if __name__ == "__main__":
    main()
