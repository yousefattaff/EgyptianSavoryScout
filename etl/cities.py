"""Search boxes for Egyptian cities the ranker can filter on.

Boxes are (south, west, north, east). A default area is used only when the
venue itself has no suburb or neighbourhood tag.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class SearchBox:
    city: str
    south: float
    west: float
    north: float
    east: float
    default_area: str | None = None

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return (self.south, self.west, self.north, self.east)

    @property
    def slug(self) -> str:
        area = (self.default_area or "city").lower().replace(" ", "-")
        city = self.city.lower().replace(" ", "-")
        return f"{city}-{area}"


SEARCH_BOXES: tuple[SearchBox, ...] = (
    SearchBox("Cairo", 29.82, 31.20, 30.17, 31.65),
    SearchBox("Giza", 29.90, 30.85, 30.13, 31.23),
    SearchBox("Alexandria", 31.08, 29.74, 31.34, 30.06),
    SearchBox("Alexandria", 30.82, 29.55, 30.95, 29.75, "Borg El Arab"),
    SearchBox("Hurghada", 27.10, 33.75, 27.32, 33.92),
    SearchBox("Hurghada", 27.35, 33.64, 27.45, 33.72, "El Gouna"),
    SearchBox("Hurghada", 27.02, 33.80, 27.10, 33.90, "Sahl Hasheesh"),
    SearchBox("Sharm El Sheikh", 27.82, 34.25, 28.08, 34.45),
    SearchBox("Luxor", 25.66, 32.60, 25.74, 32.72),
    SearchBox("Aswan", 24.05, 32.87, 24.12, 32.95),
    SearchBox("Dahab", 28.47, 34.49, 28.53, 34.54),
    SearchBox("Marsa Alam", 25.05, 34.87, 25.10, 34.92),
    SearchBox("Port Said", 31.23, 32.27, 31.29, 32.33),
    SearchBox("Ismailia", 30.56, 32.23, 30.63, 32.30),
    SearchBox("Suez", 29.94, 32.52, 30.01, 32.58),
    SearchBox("Mansoura", 31.02, 31.35, 31.07, 31.42),
    SearchBox("Tanta", 30.77, 30.98, 30.82, 31.02),
    SearchBox("Fayoum", 29.29, 30.82, 29.34, 30.87),
    SearchBox("Asyut", 27.16, 31.16, 27.20, 31.20),
    SearchBox("Sohag", 26.54, 31.68, 26.57, 31.72),
    SearchBox("Qena", 26.14, 32.71, 26.18, 32.75),
    SearchBox("Damietta", 31.40, 31.79, 31.45, 31.83),
    SearchBox("Marsa Matruh", 31.34, 27.20, 31.37, 27.27),
)


def boxes_for(names: list[str] | None) -> list[SearchBox]:
    if not names:
        return list(SEARCH_BOXES)
    wanted = {name.casefold() for name in names}
    selected = [box for box in SEARCH_BOXES if box.city.casefold() in wanted]
    if not selected:
        known = ", ".join(sorted({box.city for box in SEARCH_BOXES}))
        raise SystemExit(f"No search boxes matched. Known cities: {known}")
    return selected
