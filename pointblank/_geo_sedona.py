"""
The geospatial steps of a PySpark DataFrame with Apache Sedona's geometry type, or Spark's own
`GEOMETRY` and `GEOGRAPHY` types (of Spark 4.1).

A column of Sedona's `geometry` type is checked with Sedona's own functions, in Spark SQL: the
step's table is made an Ibis table on the Spark session (through a temporary view, with the
column as Ibis's `geometry` type, which Spark compiles as a cast that Sedona takes), and the step
runs on it as it does on DuckDB or PostGIS, with the `ST_` functions of Sedona (whose names are
mostly PostGIS's). The results are made a PySpark DataFrame again, from the SQL of their Ibis
expression, so that the step's counts and extracts are those of a PySpark DataFrame.

A check across rows reads the geometries as EWKB instead, and checks them on the executors as
those of a binary column are (see `as_sedona_wkb()`).

Spark's own types have no spatial functions but those that read and write WKB, so every step reads
their geometries as WKB (see `with_spark_wkb()`).
"""

from __future__ import annotations

import functools
import inspect
import uuid
import weakref
from collections.abc import Callable
from typing import Any

import narwhals as nw

# The class of Sedona's geometry type in Spark (a user-defined type, whose Python class is in the
# `apache-sedona` package)
_SEDONA_GEOMETRY = "org.apache.spark.sql.sedona_sql.UDT.GeometryUDT"

# The Ibis connections to the Spark sessions
_CONNECTIONS: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()

# The CRSs of the geometries of the columns of Spark's own types of the PySpark DataFrames that
# `with_spark_wkb()` made WKB, by column
_SPARK_CRSS: weakref.WeakKeyDictionary[Any, dict[str, list[str]]] = weakref.WeakKeyDictionary()


def _spark_frame(tbl: Any) -> Any:
    """The PySpark DataFrame of a table, or `None` if it isn't one."""
    if isinstance(tbl, (nw.DataFrame, nw.LazyFrame)):
        implementation = tbl.implementation
        tbl = tbl.to_native()
    else:
        try:
            implementation = nw.from_native(tbl).implementation
        except TypeError:
            return None
    if implementation.is_pyspark() or implementation.is_pyspark_connect():
        return tbl
    return None


def is_sedona_type(dtype: Any) -> bool:
    """Whether a PySpark data type is Sedona's geometry type."""
    scala_udt = getattr(dtype, "scalaUDT", None)
    try:
        return callable(scala_udt) and scala_udt() == _SEDONA_GEOMETRY
    except Exception:  # pragma: no cover
        return False


def sedona_columns(tbl: Any) -> list[str]:
    """The columns of Sedona's geometry type of a PySpark DataFrame (none for any other table)."""
    frame = _spark_frame(tbl)
    if frame is None:
        return []
    return [field.name for field in frame.schema.fields if is_sedona_type(field.dataType)]


def is_spark_geo_type(dtype: Any) -> bool:
    """Whether a PySpark data type is Spark's own `GEOMETRY` or `GEOGRAPHY` type."""
    kind = type(dtype)
    return kind.__module__.startswith("pyspark.") and kind.__name__ in (
        "GeometryType",
        "GeographyType",
    )


def spark_geo_columns(tbl: Any) -> dict[str, Any]:
    """
    The columns of Spark's own `GEOMETRY` and `GEOGRAPHY` types of a PySpark DataFrame, with their
    types (none for any other table).
    """
    frame = _spark_frame(tbl)
    if frame is None:
        return {}
    return {
        field.name: field.dataType
        for field in frame.schema.fields
        if is_spark_geo_type(field.dataType)
    }


def is_spark_geography(tbl: Any, column: Any) -> bool:
    """Whether `column` of a table is a column of Spark's own `GEOGRAPHY` type."""
    dtype = spark_geo_columns(tbl).get(column) if isinstance(column, str) else None
    return type(dtype).__name__ == "GeographyType"


def geometries_as_wkb(frame: Any) -> Any:
    """
    A PySpark DataFrame with its columns of Sedona's geometry type as EWKB (WKB with each
    geometry's SRID), and those of Spark's own types as WKB, for collecting its rows.
    """
    columns = sedona_columns(frame)
    if columns:
        from pyspark.sql import functions as F

        frame = frame.withColumns(
            {column: F.expr(f"ST_AsEWKB({_quoted(column)})") for column in columns}
        )
    for column in spark_geo_columns(frame):
        frame = _spark_wkb(frame, column)
    return frame


@functools.cache
def _compiler() -> Any:
    """
    Ibis's compiler for PySpark, with Ibis's spatial operations compiled as Sedona's functions
    (which Ibis has none of for PySpark).
    """
    import ibis.expr.operations as ops
    from ibis.backends.sql.compilers.pyspark import PySparkCompiler

    class SedonaCompiler(PySparkCompiler):
        __slots__ = ()

        # pyrefly: ignore[bad-override]  # the parent's dict is typed by the operations it has
        SIMPLE_OPS = {
            **PySparkCompiler.SIMPLE_OPS,
            ops.GeoArea: "st_area",
            ops.GeoAsBinary: "st_asbinary",
            ops.GeoAsEWKB: "st_asewkb",
            ops.GeoAsEWKT: "st_asewkt",
            ops.GeoAsText: "st_astext",
            ops.GeoAzimuth: "st_azimuth",
            ops.GeoBuffer: "st_buffer",
            ops.GeoCentroid: "st_centroid",
            ops.GeoContains: "st_contains",
            ops.GeoCoveredBy: "st_coveredby",
            ops.GeoCovers: "st_covers",
            ops.GeoCrosses: "st_crosses",
            ops.GeoDWithin: "st_dwithin",
            ops.GeoDifference: "st_difference",
            ops.GeoDisjoint: "st_disjoint",
            ops.GeoDistance: "st_distance",
            ops.GeoEndPoint: "st_endpoint",
            ops.GeoEnvelope: "st_envelope",
            ops.GeoEquals: "st_equals",
            ops.GeoFlipCoordinates: "st_flipcoordinates",
            ops.GeoGeometryType: "st_geometrytype",
            ops.GeoIntersection: "st_intersection",
            ops.GeoIntersects: "st_intersects",
            ops.GeoIsValid: "st_isvalid",
            ops.GeoLength: "st_length",
            ops.GeoLineMerge: "st_linemerge",
            ops.GeoNPoints: "st_npoints",
            ops.GeoNRings: "st_nrings",
            ops.GeoOrderingEquals: "st_orderingequals",
            ops.GeoOverlaps: "st_overlaps",
            ops.GeoPerimeter: "st_perimeter",
            ops.GeoPoint: "st_point",
            ops.GeoPointN: "st_pointn",
            ops.GeoSRID: "st_srid",
            ops.GeoSetSRID: "st_setsrid",
            ops.GeoStartPoint: "st_startpoint",
            ops.GeoTouches: "st_touches",
            ops.GeoUnaryUnion: "st_union_aggr",
            ops.GeoUnion: "st_union",
            ops.GeoWithin: "st_within",
            ops.GeoX: "st_x",
            ops.GeoXMax: "st_xmax",
            ops.GeoXMin: "st_xmin",
            ops.GeoY: "st_y",
            ops.GeoYMax: "st_ymax",
            ops.GeoYMin: "st_ymin",
        }

        def visit_GeoGeometryN(self, op: Any, *, arg: Any, n: Any) -> Any:
            # (Sedona counts the parts from 0, and Ibis, as PostGIS does, from 1)
            return self.f.st_geometryn(arg, n - 1)

        def visit_ArrayIndex(self, op: Any, *, arg: Any, index: Any) -> Any:
            # (an index past the end gives `NULL`, as in DuckDB and PostGIS, where Spark's
            # `element_at()` fails in ANSI mode, which is Spark 4's default)
            return self.f.try_element_at(arg, index + 1)

    return SedonaCompiler()


def _connection(spark: Any) -> Any:
    """
    The Ibis connection to a Spark session, with Sedona's functions (see `_compiler()`). (Ibis
    sets the session's time zone to UTC when it connects, which is set back, since the steps' SQL
    doesn't depend on it.)
    """
    con = _CONNECTIONS.get(spark)
    if con is None:
        import ibis

        keys = ("spark.sql.session.timeZone", "spark.sql.mapKeyDedupPolicy")
        before = {key: spark.conf.get(key, None) for key in keys}
        con = ibis.pyspark.connect(spark)
        for key, value in before.items():
            if value is None:
                spark.conf.unset(key)
            else:
                spark.conf.set(key, value)
        # (the steps' functions are Sedona's, which need no registering, and Ibis would fail to
        # give a Spark type for their geometries if it tried)
        con._register_udfs = lambda expr: None
        con._register_in_memory_table = functools.partial(_register_in_memory_table, spark)
        con.compiler = _compiler()
        _CONNECTIONS[spark] = con
    return con


def _register_in_memory_table(spark: Any, op: Any) -> None:
    """
    Make an Ibis in-memory table a temporary view of the Spark session, from its rows. (Ibis makes
    it from a pandas DataFrame, which has an integer column with a null as floats, which Spark
    then reads as nulls.)
    """
    from ibis.backends.pyspark.datatypes import PySparkSchema

    table = op.data.to_pyarrow(op.schema)
    rows = list(zip(*(column.to_pylist() for column in table.columns)))
    frame = spark.createDataFrame(rows, schema=PySparkSchema.from_ibis(op.schema))
    frame.createOrReplaceTempView(op.name)


class SedonaTable:
    """
    A PySpark DataFrame with Sedona geometry columns as an Ibis table (`table`), through a
    temporary view that `close()` drops.
    """

    def __init__(self, frame: Any) -> None:
        import ibis.expr.datatypes as dt

        self._spark = frame.sparkSession
        self._view = f"pb_geo_{uuid.uuid4().hex}"
        frame.createOrReplaceTempView(self._view)
        table = _connection(self._spark).table(self._view)
        self.table = table.mutate(
            **{name: table[name].cast(dt.geometry) for name in sedona_columns(frame)}
        )

    def close(self) -> None:
        self._spark.catalog.dropTempView(self._view)


def as_spark(expr: Any) -> Any:
    """The PySpark DataFrame of an Ibis expression on a Spark session."""
    import ibis

    con: Any = ibis.get_backend(expr)
    # (the in-memory tables that the expression joins to are made temporary views, as Ibis does
    # when it runs an expression)
    con._run_pre_execute_hooks(expr)
    return con.raw_sql(con.compile(expr))


def _as_spark_results(out: Any) -> Any:
    """The results of a step, with an Ibis table of them made a PySpark DataFrame."""
    if isinstance(out, tuple):
        return (_as_spark_results(out[0]), *out[1:])
    native = nw.to_native(out) if isinstance(out, (nw.DataFrame, nw.LazyFrame)) else out
    if type(native).__module__.startswith("ibis"):
        spark = as_spark(native)
        return nw.from_native(spark) if native is not out else spark
    return out


def _step_column(bound: inspect.BoundArguments) -> Any:
    """The column of a step's function (its `column`, or that of its `measure`)."""
    if "measure" in bound.arguments:
        return getattr(bound.arguments["measure"], "column", None)
    return bound.arguments.get("column")


def _like(tbl: Any, frame: Any) -> Any:
    """A table as a step's function was given `tbl`: as Narwhals if it was."""
    return nw.from_native(frame) if isinstance(tbl, (nw.DataFrame, nw.LazyFrame)) else frame


def _quoted(column: str) -> str:
    return "`" + column.replace("`", "``") + "`"


def in_sedona(function: Callable[..., Any]) -> Callable[..., Any]:
    """
    Run a check of each row (a step's function, with a `tbl` and a `column`, or a `measure` with
    one) on an Ibis table of its PySpark DataFrame when the column is of Sedona's geometry type,
    and give its results as a PySpark DataFrame.
    """
    signature = inspect.signature(function)

    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        bound = signature.bind(*args, **kwargs)
        tbl = bound.arguments["tbl"]
        column = _step_column(bound)
        if isinstance(column, str) and column in spark_geo_columns(tbl):
            return _with_spark_wkb_step(function, bound, tbl, column)
        if not isinstance(column, str) or column not in sedona_columns(tbl):
            return function(*args, **kwargs)
        sedona = SedonaTable(_spark_frame(tbl))
        try:
            bound.arguments["tbl"] = _like(tbl, sedona.table)
            return _as_spark_results(function(*bound.args, **bound.kwargs))
        finally:
            sedona.close()

    return wrapper


def as_sedona_wkb(function: Callable[..., Any]) -> Callable[..., Any]:
    """
    Run a check across rows (a step's function, as for `in_sedona()`) with a column of Sedona's
    geometry type made EWKB (WKB with each geometry's SRID), so that its geometries are checked on
    the executors as those of a binary column are (see `pointblank._geo_spark`), and give its
    results with the column as it was.
    """
    signature = inspect.signature(function)

    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        bound = signature.bind(*args, **kwargs)
        tbl = bound.arguments["tbl"]
        column = _step_column(bound)
        if isinstance(column, str) and column in spark_geo_columns(tbl):
            return _with_spark_wkb_step(function, bound, tbl, column)
        if not isinstance(column, str) or column not in sedona_columns(tbl):
            return function(*args, **kwargs)
        from pyspark.sql import functions as F

        bound.arguments["tbl"] = _like(tbl, with_sedona_wkb(_spark_frame(tbl), column))
        geometry = F.expr(f"ST_GeomFromEWKB({_quoted(column)})")
        return _map_results(
            function(*bound.args, **bound.kwargs),
            lambda results: results.withColumn(column, geometry),
        )

    return wrapper


def with_sedona_wkb(frame: Any, column: str) -> Any:
    """
    A PySpark DataFrame with a column of Sedona's geometry type as EWKB (WKB with each geometry's
    SRID), with the column's CRS (see `_sedona_crs()`), which its WKB hasn't, remembered for
    `pointblank._geo.column_crs()`.
    """
    from pyspark.sql import functions as F

    from pointblank._geo import _remember_crs

    crs = _sedona_crs(frame, column)
    frame = frame.withColumn(column, F.expr(f"ST_AsEWKB({_quoted(column)})"))
    if crs is not None:
        _remember_crs(frame, {column: crs})
    return frame


def _sedona_crs(frame: Any, column: str) -> str | None:
    """
    The CRS of the geometries of a column of Sedona's geometry type (from their SRID), or `None`
    if they have none, or don't all have the same one.
    """
    found = (
        frame.selectExpr(f"ST_SRID({_quoted(column)}) AS srid")
        .where("srid IS NOT NULL AND srid != 0")
        .distinct()
        .limit(2)
        .collect()
    )
    return f"EPSG:{found[0].srid}" if len(found) == 1 else None


def _with_spark_wkb_step(
    function: Callable[..., Any], bound: inspect.BoundArguments, tbl: Any, column: str
) -> Any:
    """
    Run a step's function with a column of Spark's own `GEOMETRY` or `GEOGRAPHY` type made WKB (see
    `with_spark_wkb()`), giving its results with the column as WKB (which its extract would have
    been made anyway, since PySpark can't collect a geometry column with a null).
    """
    bound.arguments["tbl"] = _like(tbl, with_spark_wkb(_spark_frame(tbl), column))
    return function(*bound.args, **bound.kwargs)


def with_spark_wkb(frame: Any, column: str) -> Any:
    """
    A PySpark DataFrame with a column of Spark's own `GEOMETRY` or `GEOGRAPHY` type as WKB, with
    the column's CRS (from its type's SRID, or from its geometries' if it's of the `ANY` SRID)
    remembered for `pointblank._geo.column_crs()`, and the CRSs of its geometries for
    `spark_crss()`.
    """
    from pointblank._geo import _remember_crs

    srid = spark_geo_columns(frame)[column].srid
    srids = _spark_srids(frame, column) if srid == -1 else [srid] if srid else []
    crss = [f"EPSG:{srid}" for srid in srids]
    frame = _spark_wkb(frame, column)
    if len(crss) == 1:
        _remember_crs(frame, {column: crss[0]})
    _SPARK_CRSS.setdefault(frame, {})[column] = crss
    return frame


def spark_crss(frame: Any, column: str) -> list[str] | None:
    """
    The CRSs of the geometries of a column of Spark's own `GEOMETRY` or `GEOGRAPHY` type that
    `with_spark_wkb()` made WKB (none if they have no SRID), or `None` for any other column.
    """
    return _SPARK_CRSS.get(frame, {}).get(column) if _spark_frame(frame) is not None else None


def _spark_wkb(frame: Any, column: str) -> Any:
    """A PySpark DataFrame with a column of Spark's own `GEOMETRY` or `GEOGRAPHY` type as WKB."""
    from pyspark.errors import AnalysisException
    from pyspark.sql import functions as F

    try:
        converted = frame.withColumn(column, F.expr(f"st_asbinary({_quoted(column)})"))
        converted.schema  # (to have Spark resolve the function now)
        return converted
    except AnalysisException:
        # (in a session with Sedona, whose `ST_AsBinary()` takes the place of Spark's and only
        # takes Sedona's geometries, the WKB is read from each geometry in Python)
        wkb = F.udf(
            lambda geometry: None if geometry is None else bytes(geometry.getBytes()), "binary"
        )
        return frame.withColumn(column, wkb(F.col(column)))


def _spark_srids(frame: Any, column: str) -> list[int]:
    """
    The distinct SRIDs (up to 5, but 0, which is none) of the geometries of a column of Spark's own
    `GEOMETRY` or `GEOGRAPHY` type of the `ANY` SRID.
    """
    from pyspark.sql import functions as F

    srid = F.udf(lambda geometry: None if geometry is None else geometry.getSrid(), "int")
    found = (
        frame.select(srid(F.col(column)).alias("srid"))
        .where("srid IS NOT NULL AND srid != 0")
        .distinct()
        .limit(5)
        .collect()
    )
    return sorted(row.srid for row in found)


def _map_results(out: Any, change: Callable[[Any], Any]) -> Any:
    """The results of a step, with `change` made to its PySpark DataFrame of them."""
    if isinstance(out, tuple):
        return (_map_results(out[0], change), *out[1:])
    frame = _spark_frame(out)
    if frame is None:
        return out
    return _like(out, change(frame))
