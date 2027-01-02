from __future__ import annotations

import datetime
import json
import os

import pytest

import pointblank as pb
from pointblank import _geo, _geo_spark

pl = pytest.importorskip("polars")
np = pytest.importorskip("numpy")
nw = pytest.importorskip("narwhals")
shapely = pytest.importorskip("shapely")

from shapely.geometry import LineString, MultiLineString, Point, Polygon, box  # noqa: E402


@pytest.fixture(scope="module")
def spark():
    if os.environ.get("SKIP_PYSPARK_TESTS", "").lower() in ("true", "1", "yes"):
        pytest.skip("PySpark tests disabled via SKIP_PYSPARK_TESTS environment variable")
    pytest.importorskip("pyspark")
    from pyspark.sql import SparkSession

    try:
        return (
            SparkSession.builder.appName("PointblankGeoSparkTests")
            .master("local[1]")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.shuffle.partitions", "2")
            .getOrCreate()
        )
    except Exception:  # pragma: no cover
        pytest.skip("PySpark can't start")


def _wkb_frame(geometries, **columns):
    # A Polars table of the geometries as WKB (the fourth missing and the eighteenth undecodable),
    # with an `id` and other columns
    wkb = shapely.to_wkb(np.asarray(geometries, dtype=object)).tolist()
    wkb[3], wkb[17] = None, b"\x01\x02junk"
    data = {"id": list(range(len(wkb))), "geometry": pl.Series(wkb, dtype=pl.Binary)}
    return pl.DataFrame(data | columns)


def _spark_table(spark, data):
    # A PySpark DataFrame of a Polars one, from its rows with a schema (not through pandas, from
    # whose missing text Spark can make the string "NaN")
    types = {
        pl.Int64: "long",
        pl.Float64: "double",
        pl.String: "string",
        pl.Binary: "binary",
        pl.Datetime: "timestamp",
    }
    schema = ", ".join(
        f"`{name}` {types[dtype.base_type()]}" for name, dtype in data.schema.items()
    )
    rows = [
        tuple(bytearray(value) if isinstance(value, bytes) else value for value in row)
        for row in data.rows()
    ]
    return spark.createDataFrame(rows, schema)


def _polygons(n=150, seed=1):
    # Boxes, with copies, near copies, bowties, empty polygons, and some big boxes over the others
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        x, y = rng.uniform(0, 100, 2)
        w, h = rng.uniform(0.5, 4, 2)
        if k % 10 == 0 and out:
            out.append(out[-1])
        elif k % 10 == 1 and out:
            out.append(shapely.affinity.translate(out[-1], 0.05, 0))
        elif k % 37 == 0:
            out.append(Polygon([(x, y), (x + w, y + h), (x + w, y), (x, y + h)]))
        elif k % 41 == 0:
            out.append(Polygon())
        elif k % 43 == 0:
            out.append(box(x, y, x + 60, y + 30))
        else:
            out.append(box(x, y, x + w, y + h))
    return out


def _lines(n=120, seed=2):
    # Lines, some starting where the one before ends, and some multilines
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        x, y = rng.uniform(0, 100, 2)
        dx, dy = rng.uniform(-5, 5, 2)
        if k % 9 == 0 and out:
            x, y = shapely.get_coordinates(out[-1])[-1]
        line = LineString([(x, y), (x + dx, y + dy), (x + dx + 1, y + dy - 2)])
        if k % 23 == 0:
            line = MultiLineString([line, LineString([(x, y + 3), (x + 2, y + 3)])])
        out.append(line)
    return out


def _points(n=80, seed=3):
    # The positions of three devices around Paris, with some in Berlin (too fast to reach), some
    # repeated, some far from the others, an empty point, and the country of each
    rng = np.random.default_rng(seed)
    out, countries = [], []
    for k in range(n):
        lon, lat = 2.35 + rng.normal(0, 0.05), 48.86 + rng.normal(0, 0.05)
        country = "FR"
        if k % 13 == 0:
            lon, lat, country = 13.4, 52.52, "DE" if k % 2 else "FR"
        if k % 11 == 0 and out:
            lon, lat = out[-1].x, out[-1].y
        if k % 17 == 0:
            lon, lat = 2.35 + 0.5 * rng.uniform(-1, 1), 48.86 + 0.5
        out.append(Point(round(lon, 3 + k % 3), round(lat, 3 + k % 3)))
        countries.append(country)
    out[30] = Point()
    countries[40], countries[41] = None, "XX"
    start = datetime.datetime(2026, 12, 1, 8)
    return _wkb_frame(
        out,
        device=["a", "b", "c"] * (n // 3) + ["a"] * (n % 3),
        t=[start + datetime.timedelta(minutes=10 * k) for k in range(n)],
        country=countries,
    )


POLYGONS = _wkb_frame(_polygons())
LINES = _wkb_frame(_lines())
POINTS = _points()
DATA = {"polygons": POLYGONS, "lines": LINES, "points": POINTS}

GEOM = "geometry"

# The steps of each row, which run in pandas UDFs, and those whose checks follow from them in
# Spark: the data of each, and the step
ROW_STEPS = {
    "valid": ("polygons", lambda v: v.col_vals_geo_valid(GEOM)),
    "valid-empty": ("polygons", lambda v: v.col_vals_geo_valid(GEOM, allow_empty=True)),
    "type": ("lines", lambda v: v.col_vals_geo_type(GEOM, types="linestring")),
    "in_region": ("polygons", lambda v: v.col_vals_geo_in_region(GEOM, region=box(0, 0, 60, 60))),
    "in_region-by": ("points", lambda v: v.col_vals_geo_in_region(GEOM, region=pb.col("country"))),
    "precision": ("points", lambda v: v.col_vals_geo_precision(GEOM, min_decimals=4)),
    "area": ("polygons", lambda v: v.col_vals_ge(pb.geo.area(GEOM), 4, na_pass=True)),
    "length": ("lines", lambda v: v.col_vals_between(pb.geo.length(GEOM), 4, 9)),
    "n_points": ("lines", lambda v: v.col_vals_le(pb.geo.n_points(GEOM), 3)),
    "radius": ("polygons", lambda v: v.col_vals_gt(pb.geo.inscribed_radius(GEOM), 0.5)),
    "x": ("points", lambda v: v.col_vals_between(pb.geo.x(GEOM), 2.3, 2.4)),
    "y": ("points", lambda v: v.col_vals_lt(pb.geo.y(GEOM), 49)),
    "not_stacked": ("points", lambda v: v.col_vals_geo_not_stacked(GEOM)),
    "speed": (
        "points",
        lambda v: v.col_vals_geo_speed(GEOM, max_speed=200, order_by="t", by="device"),
    ),
    "not_isolated-points": (
        "points",
        lambda v: v.col_vals_geo_not_isolated(GEOM, max_distance=0.1, min_rows=2),
    ),
}

# The steps across rows, which run in groups of the geometries near each other (and the coverage,
# whose distinct geometries are collected)
PAIR_STEPS = {
    "not_overlapping": ("polygons", lambda v: v.col_vals_geo_not_overlapping(GEOM)),
    "not_overlapping-max": (
        "polygons",
        lambda v: v.col_vals_geo_not_overlapping(GEOM, max_overlap=1.0),
    ),
    "not_stacked-within": ("polygons", lambda v: v.col_vals_geo_not_stacked(GEOM, within=0.1)),
    "not_isolated": (
        "polygons",
        lambda v: v.col_vals_geo_not_isolated(GEOM, max_distance=1.5, min_rows=2),
    ),
    "noded": ("lines", lambda v: v.col_vals_geo_noded(GEOM)),
    "not_dangling": ("lines", lambda v: v.col_vals_geo_not_dangling(GEOM, tolerance=1.0)),
    "not_isolated-lines": ("lines", lambda v: v.col_vals_geo_not_isolated(GEOM, max_distance=2)),
    "not_stacked-lines": ("lines", lambda v: v.col_vals_geo_not_stacked(GEOM, within=3)),
    "coverage": ("polygons", lambda v: v.col_vals_geo_coverage(GEOM, gap_width=0.5)),
}


def _reasons(validation):
    # The reasons of the failing rows, by their `id`
    extract = nw.from_native(validation.get_data_extracts(i=1, frame=True))
    if isinstance(extract, nw.LazyFrame):
        extract = extract.collect()
    return dict(zip(extract["id"].to_list(), extract["pb_reason_"].to_list()))


def _same_as_polars(spark, name, step):
    data = DATA[name]
    expected = step(pb.Validate(data)).interrogate()
    validation = step(pb.Validate(_spark_table(spark, data))).interrogate()
    info, expected_info = validation.validation_info[0], expected.validation_info[0]
    assert not info.eval_error and not expected_info.eval_error
    assert (info.n_passed, info.n_failed) == (expected_info.n_passed, expected_info.n_failed)
    assert 0 < info.n_failed < info.n
    assert info.val_info == expected_info.val_info
    assert info.notes == expected_info.notes
    if "pb_reason_" in nw.from_native(expected.get_data_extracts(i=1, frame=True)).columns:
        assert _reasons(validation) == _reasons(expected)


@pytest.mark.parametrize("case", list(ROW_STEPS))
def test_steps_of_each_row_on_the_executors(spark, case):
    _same_as_polars(spark, *ROW_STEPS[case])


@pytest.mark.parametrize("group_rows", [5000, 7, 1])
@pytest.mark.parametrize("case", list(PAIR_STEPS))
def test_steps_across_rows_on_the_executors(spark, monkeypatch, case, group_rows):
    # (with groups of many geometries, and of a few, so that most geometries' neighbours are in
    # other groups)
    monkeypatch.setattr(_geo_spark, "_GROUP_ROWS", group_rows)
    _same_as_polars(spark, *PAIR_STEPS[case])


def test_wkt_on_the_executors(spark):
    data = POLYGONS.with_columns(
        pl.Series(GEOM, [None if g is None else g.wkt for g in _polygons()]).alias("wkt")
    ).drop(GEOM)
    tbl = _spark_table(spark, data)
    validation = (
        pb.Validate(tbl)
        .col_vals_geo_valid("wkt", format="wkt")
        .col_vals_geo_not_overlapping("wkt", format="wkt")
        .interrogate()
    )
    expected = (
        pb.Validate(data)
        .col_vals_geo_valid("wkt", format="wkt")
        .col_vals_geo_not_overlapping("wkt", format="wkt")
        .interrogate()
    )
    units = [(info.n_passed, info.n_failed) for info in validation.validation_info]
    assert units == [(info.n_passed, info.n_failed) for info in expected.validation_info]


# The number of the geometries that each one's bounds, grown by a distance, meet
def _near(geometries, counts, reach):
    values = geometries.values
    present = np.flatnonzero([g is not None and not shapely.is_empty(g) for g in values])
    near = np.zeros(len(values), dtype=np.int64)
    boxes = shapely.box(*shapely.bounds(values[present]).T)
    tree = shapely.STRtree(boxes)
    i, j = tree.query(shapely.buffer(boxes, reach, cap_style="square", join_style="mitre"))
    np.add.at(near, present[i], counts[present[j]])
    return {"pb_near_": near}


@pytest.mark.parametrize("group_rows", [5000, 3])
@pytest.mark.parametrize(
    "reach,shapes",
    [(0.0, "points"), (0.0, "polygons"), (2.0, "polygons"), (0.5, "points")],
)
def test_groups_have_the_neighbours_of_their_geometries(
    spark, monkeypatch, group_rows, reach, shapes
):
    # Each geometry's result depends on the geometries within the reach, by their bounds, which
    # are in its group whatever its group is
    monkeypatch.setattr(_geo_spark, "_GROUP_ROWS", group_rows)
    rng = np.random.default_rng(4)
    if shapes == "points":
        # (a grid of points, many repeated, which have no size for the cells)
        geometries = shapely.points(rng.integers(0, 12, (200, 2)).astype(float))
    else:
        x, y = rng.uniform(0, 50, (2, 200))
        geometries = shapely.box(x, y, x + rng.uniform(0, 3, 200), y + rng.uniform(0, 3, 200))
    data = _wkb_frame(list(geometries))

    def compute(geometries, counts):
        return _near(geometries, counts, reach)

    added = {"pb_near_": "int64"}
    tbl = _spark_table(spark, data)
    out = _geo.with_geo_values(
        tbl, GEOM, step="s", added=added, compute=compute, counted=True, reach=reach
    )
    rows = sorted(out.to_native().select("id", "pb_near_").collect(), key=lambda row: row["id"])
    near = [row["pb_near_"] for row in rows]
    # (the expected: every row with every other, which `counted` gives as 1 row each)
    expected = _geo.with_geo_values(
        data, GEOM, step="s", added=added, compute=compute, counted=True
    )["pb_near_"].to_list()
    assert near == expected
    assert near[3] is None and near[17] == 0


def test_a_column_of_only_missing_geometries_on_the_executors(spark):
    # (with no bounds, for the grid's cells)
    data = pl.DataFrame(
        {"id": [1, 2, 3], GEOM: pl.Series([None, b"\x01\x02junk", None], dtype=pl.Binary)}
    )
    tbl = _spark_table(spark, data)
    validation = pb.Validate(tbl).col_vals_geo_not_overlapping(GEOM).interrogate()
    expected = pb.Validate(data).col_vals_geo_not_overlapping(GEOM).interrogate()
    info, expected_info = validation.validation_info[0], expected.validation_info[0]
    assert (info.n_passed, info.n_failed) == (expected_info.n_passed, expected_info.n_failed)


def test_values_with_a_key_on_the_executors(spark):
    # An integer key that's missing in a row comes to pandas as a float, and is given back whole
    wkb = bytearray(shapely.to_wkb(Point(1, 2)))

    def compute(geometries, keys):
        return {"pb_key_": [None if key is None else f"{key!r}" for key in keys]}

    rows = [(1, wkb, 1), (2, wkb, None), (3, wkb, 3)]
    tbl = spark.createDataFrame(rows, f"id long, {GEOM} binary, key long")
    out = _geo.with_geo_values(
        tbl, GEOM, step="s", added={"pb_key_": "string"}, compute=compute, by="key"
    )
    rows = sorted(out.to_native().select("id", "pb_key_").collect(), key=lambda row: row["id"])
    assert [row["pb_key_"] for row in rows] == ["1", None, "3"]


def test_a_column_name_with_a_dot_on_the_executors(spark):
    # (which Spark would read as a struct's field)
    wkb = bytearray(shapely.to_wkb(Point(1, 2)))
    tbl = spark.createDataFrame([(1, wkb), (2, None)], "id long, `geo.metry` binary")

    def compute(geometries):
        return {"pb_x_": shapely.get_x(geometries.values)}

    out = _geo.with_geo_values(
        tbl, "geo.metry", step="s", added={"pb_x_": "float64"}, compute=compute
    )
    rows = sorted(out.to_native().select("id", "pb_x_").collect(), key=lambda row: row["id"])
    assert [row["pb_x_"] for row in rows] == [1.0, None]


def test_a_missing_shapely_on_the_executors(spark, monkeypatch):
    message = "col_vals_geo_valid\\(\\) needs shapely 2.1.1 or later on the Spark executors"
    executor_shapely = _geo_spark._executor_shapely

    def without_shapely(step):
        # (on the executor, where the UDF brings this function and its own copy of
        # `_executor_shapely()`, whose shapely is missing for the time of the call, as the
        # executor's Python process is used again)
        names = executor_shapely.__globals__
        found = names["_shapely_or_none"]
        names["_shapely_or_none"] = lambda: None
        try:
            return executor_shapely(step)
        finally:
            names["_shapely_or_none"] = found

    monkeypatch.setattr(_geo_spark, "_executor_shapely", without_shapely)
    tbl = _spark_table(spark, POLYGONS)
    with pytest.raises(Exception, match=message):
        pb.Validate(tbl).col_vals_geo_valid(GEOM).interrogate()
    with pytest.raises(Exception, match=message.replace("valid", "not_overlapping")):
        pb.Validate(tbl).col_vals_geo_not_overlapping(GEOM).interrogate()


def test_z_order():
    x, y = np.array([0, 1, 0, 1, 2]), np.array([0, 0, 1, 1, 0])
    assert _geo_spark._z_order(x, y).tolist() == [0, 1, 2, 3, 4]
    top = 2**_geo_spark._Z_BITS - 1
    assert (
        _geo_spark._z_order(np.array([top]), np.array([top]))[0]
        == 2 ** (2 * _geo_spark._Z_BITS) - 1
    )


def _spark_geo_table(spark, data, dtype):
    # A PySpark DataFrame of a Polars one with its geometry column of Spark's own `GEOMETRY` or
    # `GEOGRAPHY` type (of Spark 4.1) `dtype`, e.g. `geometry(3857)` (whose geometries have the
    # SRID of the type, or 3857 and 4326 in turn for `geometry(any)`)
    types = pytest.importorskip("pyspark.sql.types")
    if not hasattr(types, "GeometryType"):
        pytest.skip("Spark's own geometry types need PySpark 4.1")
    spark.conf.set("spark.sql.geospatial.enabled", "true")
    kind, srid = dtype.rstrip(")").split("(")
    geo_type = types.GeometryType if kind == "geometry" else types.GeographyType
    value = types.Geometry if kind == "geometry" else types.Geography
    fields = [
        types.StructField(name, geo_type("ANY" if srid == "any" else int(srid)))
        if name == GEOM
        else _spark_table(spark, data.select(name)).schema.fields[0]
        for name in data.columns
    ]
    rows = [
        tuple(
            value(bytearray(wkb), (3857, 4326)[k % 2] if srid == "any" else int(srid))
            if name == GEOM and wkb is not None
            else wkb
            for name, wkb in row.items()
        )
        for k, row in enumerate(data.iter_rows(named=True))
    ]
    return spark.createDataFrame(rows, types.StructType(fields))


def _with_crs(data, dtype):
    # The Polars table as a PyArrow one whose geometry column has the CRS of the SRID of a Spark
    # type (`_spark_geo_table()`), or the Polars table if it has none (or the geometries have two)
    srid = dtype.rstrip(")").split("(")[1]
    if srid in ("0", "any"):
        return data
    pa = pytest.importorskip("pyarrow")
    table = data.to_arrow()
    metadata = {
        "ARROW:extension:name": "geoarrow.wkb",
        "ARROW:extension:metadata": json.dumps({"crs": f"EPSG:{srid}"}),
    }
    field = pa.field(GEOM, pa.binary(), metadata=metadata)
    return table.set_column(
        table.schema.get_field_index(GEOM), field, table[GEOM].cast(pa.binary())
    )


SPARK_GEO_TYPES = ["geometry(0)", "geometry(3857)", "geometry(any)", "geography(4326)"]


@pytest.mark.parametrize("dtype", SPARK_GEO_TYPES)
@pytest.mark.parametrize(
    "case", ["valid", "type", "in_region", "area", "not_stacked", "not_overlapping", "noded"]
)
def test_steps_of_spark_geometry_types(spark, case, dtype):
    # (the geometries are read as WKB, and checked as those of a binary column are)
    name, step = {**ROW_STEPS, **PAIR_STEPS}[case]
    data = DATA[name]
    validation = step(pb.Validate(_spark_geo_table(spark, data, dtype))).interrogate()
    expected = step(pb.Validate(_with_crs(data, dtype))).interrogate()
    info, expected_info = validation.validation_info[0], expected.validation_info[0]
    assert not info.eval_error
    assert (info.n_passed, info.n_failed) == (expected_info.n_passed, expected_info.n_failed)
    notes = dict(info.notes)
    if dtype.startswith("geography") and case not in ("type", "area"):
        # (a note says that shapely takes the edges to be straight in longitude and latitude)
        note = notes.pop("geo_spark_geography")["text"]
        assert note.startswith("The Spark geographies were read as WKB and checked with shapely")
    assert notes == expected_info.notes
    if "pb_reason_" in nw.from_native(expected.get_data_extracts(i=1, frame=True)).columns:
        assert _reasons(validation) == _reasons(expected)

    # (the extract has the geometries as WKB, since PySpark can't collect a geometry column with
    # a null)
    extract = nw.from_native(validation.get_data_extracts(i=1, frame=True))
    assert extract.schema[GEOM] == nw.Binary


def test_spark_geometry_types_in_maps_and_regions(spark):
    # (the first rows of the table of a step's map, and the polygons of a region's table, are
    # collected with the geometries as WKB, since PySpark can't collect them with a null)
    from pointblank._geo_map import step_map

    tbl = _spark_geo_table(spark, POLYGONS, "geometry(0)")
    validation = pb.Validate(tbl).col_vals_geo_valid(GEOM).interrogate()
    extract = validation.get_data_extracts(i=1, frame=True)
    # (the valid polygons are drawn in grey, around the failing ones)
    assert 'fill="#9A9A9A"' in step_map(tbl, GEOM, extract, shown=10)

    wkb = [shapely.to_wkb(box(0, 40, 10, 50)), None]
    region = pl.DataFrame({GEOM: pl.Series(wkb, dtype=pl.Binary)})
    validation = (
        pb.Validate(POINTS)
        .col_vals_geo_in_region(GEOM, region=_spark_geo_table(spark, region, "geometry(4326)"))
        .interrogate()
    )
    expected = pb.Validate(POINTS).col_vals_geo_in_region(GEOM, region=region).interrogate()
    info, expected_info = validation.validation_info[0], expected.validation_info[0]
    assert not info.eval_error
    assert (info.n_passed, info.n_failed) == (expected_info.n_passed, expected_info.n_failed)


@pytest.mark.parametrize(
    "dtype, note",
    [
        ("geometry(3857)", "The CRS of `geometry` is EPSG:3857."),
        ("geography(4326)", "The CRS of `geometry` is EPSG:4326, not EPSG:3857."),
        (
            "geometry(0)",
            "`geometry` has no CRS (its geometries have no SRID), so it doesn't match EPSG:3857.",
        ),
        (
            "geometry(any)",
            "The geometries of `geometry` have different CRSs (EPSG:3857 and EPSG:4326), so the "
            "column doesn't match EPSG:3857.",
        ),
    ],
)
def test_crs_of_spark_geometry_types(spark, dtype, note):
    tbl = _spark_geo_table(spark, POINTS, dtype)
    validation = pb.Validate(tbl).col_geo_crs_match(GEOM, crs=3857).interrogate()
    assert validation.validation_info[0].notes["geo_crs_match"]["text"] == note

    schema = {name: dtype for name, dtype in pb.Schema(tbl=tbl).columns}
    assert schema[GEOM] == {
        "geometry(3857)": "geometry[EPSG:3857]",
        "geography(4326)": "geography[EPSG:4326]",
    }.get(dtype, "geometry")
