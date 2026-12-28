"""Portable brush operations independent of the optional study archive."""


def catalog():
    """The distribution no longer bundles completed studies."""
    return []


def brush_catalog():
    """List the portable plain-paper gestures in tinghua.studies.brushes."""
    return [
        dict(name=name, paper="plain", version=1, description=note)
        for name, note in (
            ("pen", "Path, half-width, pressure, tool, RGB and opacity."),
            ("pencil", "Preserve width and pressure curves. Tool and load control coverage."),
            ("flat", "Two edge angles, endpoint spans and four pressures define a flat brush."),
            ("silk", "Three guide points, spread and an open or close exit."),
            ("blade", "Five pressure gestures on flat paper. See KNIFE for the original gesture keys."),
            ("shade", "Shade toward a receiving side or spread in both directions."),
        )
    ]
