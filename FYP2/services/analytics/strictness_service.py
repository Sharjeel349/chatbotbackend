"""Compare grading outcomes within one course, accounting for earlier grades."""

from collections import defaultdict

from psycopg2.extras import RealDictCursor

from FYP2.core.config import LEVEL_GAP_PP, MIN_COMPARABLE_GRADES, MIN_PEERS_PER_BAND


def _grade_history(cur, course_ids):
    # SM (spring), UM (summer), FM (fall) do not sort chronologically as strings.
    # The window excludes the entire term being scored, including its other courses.
    cur.execute(
        """
        WITH grades AS (
            SELECT e.student_id, co.course_id, co.teacher_id, e.grade, c.credit_hours,
                   LEFT(co.session, 4) AS year,
                   CASE RIGHT(co.session, 2) WHEN 'SM' THEN 1 WHEN 'UM' THEN 2 WHEN 'FM' THEN 3 END AS term,
                   CASE e.grade WHEN 'A' THEN 4 WHEN 'B' THEN 3 WHEN 'C' THEN 2
                                WHEN 'D' THEN 1 WHEN 'F' THEN 0 END AS points
            FROM Enrolment e
            JOIN Course_Offering co ON co.offering_id = e.offering_id
            JOIN Course c ON c.course_id = co.course_id AND c.sos = co.sos
            WHERE e.grade IN ('A', 'B', 'C', 'D', 'F')
              AND co.session ~ '^[0-9]{4}(SM|UM|FM)$'
              AND EXISTS (
                  SELECT 1 FROM Student_Session ss
                  WHERE ss.sid = e.student_id AND ss.session = co.session AND ss.status = 'Completed'
              )
        ), history AS (
            SELECT course_id, teacher_id, grade,
                   (SUM(points * credit_hours) OVER earlier)::numeric
                   / NULLIF(SUM(credit_hours) OVER earlier, 0) AS prior_gpa
            FROM grades
            WINDOW earlier AS (
                PARTITION BY student_id ORDER BY year, term
                GROUPS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            )
        )
        SELECT course_id, teacher_id,
               width_bucket(prior_gpa, ARRAY[2.0, 2.5, 3.0, 3.5]) AS band,
               COUNT(*) AS graded,
               COUNT(*) FILTER (WHERE grade = 'A') AS a_count,
               COUNT(*) FILTER (WHERE grade = 'B') AS b_count,
               COUNT(*) FILTER (WHERE grade = 'C') AS c_count,
               COUNT(*) FILTER (WHERE grade = 'D') AS d_count,
               COUNT(*) FILTER (WHERE grade = 'F') AS f_count
        FROM history
        WHERE course_id = ANY(%s) AND teacher_id IS NOT NULL
        GROUP BY course_id, teacher_id, band
        """,
        (course_ids,),
    )
    history = defaultdict(list)
    for row in cur.fetchall():
        history[row["course_id"]].append(row)
    return history


def _teacher_stats(teacher_id, course_history):
    """Compare the teacher with other instructors teaching this same subject."""
    own = [row for row in course_history if row["teacher_id"] == teacher_id]
    total = sum(row["graded"] for row in own)
    matched = peer_total = observed = 0
    expected = 0.0

    for row in own:
        if row["band"] is None:
            continue  # No earlier grades, so this student has no comparable GPA.
        peers = [p for p in course_history
                 if p["teacher_id"] != teacher_id and p["band"] == row["band"]]
        count = sum(p["graded"] for p in peers)
        if count < MIN_PEERS_PER_BAND:
            continue
        peer_low = sum(p["d_count"] + p["f_count"] for p in peers)
        # Give the comparison group the same GPA mix as this teacher's class.
        expected += row["graded"] * peer_low / count
        observed += row["d_count"] + row["f_count"]
        matched += row["graded"]
        peer_total += count

    level = "Insufficient data"
    observed_rate = expected_rate = gap = None
    # A handful of repeat students should not represent an entire first-year class.
    if min(matched, peer_total) >= MIN_COMPARABLE_GRADES and matched >= total / 2:
        observed_rate = round(100 * observed / matched, 1)
        expected_rate = round(100 * expected / matched, 1)
        gap = round(100 * (observed - expected) / matched, 1)
        level = "Typical"
        if gap >= LEVEL_GAP_PP:
            level = "Higher"
        elif gap <= -LEVEL_GAP_PP:
            level = "Lower"

    # Include every completed grade, even when there is no GPA match.
    def rate(*keys):
        if not total:
            return None
        count = sum(row[key] for row in own for key in keys)
        return round(100 * count / total, 1)

    return {
        "strictness_level": level,
        "total_graded": total,
        "a_rate": rate("a_count"),
        "b_rate": rate("b_count"),
        "c_rate": rate("c_count"),
        "d_rate": rate("d_count"),
        "f_rate": rate("f_count"),
        "df_rate": rate("d_count", "f_count"),
        "comparable_grades": matched,
        "peer_grades": peer_total,
        "observed_df_rate": observed_rate,
        "expected_df_rate": expected_rate,
        "difference_pp": gap,
    }


def _reports(cur, offerings):
    """Fetch the history once, even when the student has several current courses."""
    courses = {}
    for row in offerings:
        courses.setdefault(row["course_id"], {
            "course_id": row["course_id"], "title": row["title"], "teachers": [],
        })
    if not courses:
        return []
    history = _grade_history(cur, list(courses))
    for row in offerings:
        course_id = row["course_id"]
        courses[course_id]["teachers"].append({
            "teacher_id": row["teacher_id"],
            "teacher_name": row["teacher_name"],
            "sections": row["sections"],
            **_teacher_stats(row["teacher_id"], history[course_id]),
        })
    return list(courses.values())


def get_course_options(db_conn):
    """List each course code once, even when it appears in multiple study plans."""
    with db_conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute(
            """
            WITH catalog AS (
                SELECT DISTINCT ON (course_id) course_id, title
                FROM Course
                ORDER BY course_id, sos DESC
            )
            SELECT c.course_id, c.title, EXISTS (
                SELECT 1 FROM Course_Offering co
                WHERE co.course_id = c.course_id AND co.teacher_id IS NOT NULL
                  AND co.session IN (SELECT session FROM Student_Session WHERE status = 'Active')
            ) AS is_active
            FROM catalog c
            ORDER BY is_active DESC, c.title, c.course_id
            """
        )
        return cur.fetchall()


def get_course_strictness(course_id, db_conn):
    """All teachers currently offering one course, including new instructors."""
    course_id = course_id.strip().upper()
    with db_conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute(
            """
            SELECT co.course_id, c.title, t.teacher_id, u.name AS teacher_name,
                   array_agg(DISTINCT cs.section_code ORDER BY cs.section_code) AS sections
            FROM Course_Offering co
            JOIN Course c ON c.course_id = co.course_id AND c.sos = co.sos
            JOIN Teacher t ON t.teacher_id = co.teacher_id
            JOIN Users u ON u.user_id = t.user_id
            JOIN Class_Section cs ON cs.section_id = co.section_id
            WHERE co.course_id = %s
              AND co.session IN (SELECT session FROM Student_Session WHERE status = 'Active')
            GROUP BY co.course_id, c.title, t.teacher_id, u.name
            ORDER BY u.name, t.teacher_id
            """,
            (course_id,),
        )
        reports = _reports(cur, cur.fetchall())
        if reports:
            return reports[0]

        cur.execute("SELECT title FROM Course WHERE course_id = %s ORDER BY sos DESC LIMIT 1", (course_id,))
        course = cur.fetchone()
        if course:
            return {"course_id": course_id, "title": course["title"], "teachers": []}
        return None


def get_current_strictness(student_id, db_conn):
    """Only the student's own active enrolments and assigned teachers."""
    with db_conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute(
            """
            SELECT co.course_id, c.title, t.teacher_id, u.name AS teacher_name,
                   array_agg(DISTINCT cs.section_code ORDER BY cs.section_code) AS sections
            FROM Enrolment e
            JOIN Course_Offering co ON co.offering_id = e.offering_id
            JOIN Course c ON c.course_id = co.course_id AND c.sos = co.sos
            JOIN Teacher t ON t.teacher_id = co.teacher_id
            JOIN Users u ON u.user_id = t.user_id
            JOIN Class_Section cs ON cs.section_id = co.section_id
            JOIN Student_Session ss ON ss.sid = e.student_id AND ss.session = co.session
            WHERE e.student_id = %s AND e.grade IS NULL AND ss.status = 'Active'
            GROUP BY co.course_id, c.title, t.teacher_id, u.name
            ORDER BY co.course_id, u.name, t.teacher_id
            """,
            (student_id,),
        )
        return _reports(cur, cur.fetchall())
