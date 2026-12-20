# FYP Database SQL Queries (`fyp_i`)

This document stores verified PostgreSQL queries for the `fyp_i` academic & EEG advising database. All queries below are written in **Python `psycopg2`-ready format** (`%s` parameters and `%%` escaped wildcards). New queries will continue to be added here over time.

> ### How to Run These Queries
> - **In Python (`psycopg2`):** Copy any query as-is and pass the parameter tuple to `cur.execute(query, (value,))`. Every `LIKE` wildcard is already escaped as `%%` (e.g. `LIKE '%%STRESS%%'`) so you will **never** get `IndexError: tuple index out of range`.
> - **In pgAdmin 4 / `psql` Query Tool:** Before running directly in pgAdmin 4:
>   1. Replace `%s` with your actual value (for example: `167`, or `'%NASEER%'` for name search).
>   2. Replace every `%%` with a single `%` (for example: `'%%STRESS%%'` → `'%STRESS%'`).
>   *(Tip: In PostgreSQL you can also use `UPPER(col) ~ 'STRESS'` instead of `LIKE` — it needs no `%` at all and works identically in both `psycopg2` and pgAdmin 4.)*

---

## 1. Stressed Students of a Specific Advisor

### 1.1 Basic List (`student_id`, `name`, `cgpa`, `semester` only) — By Advisor ID
Returns only the students under a given advisor (`teacher_id`) who have at least one recorded stress event in either chat (`chat_message.emotion`) or EEG (`eeg_state.mind_state`).

- **Python usage:** `cur.execute(query, (teacher_id,))` (e.g. `(167,)`)
- **pgAdmin 4 change:** Replace `%s` with `167` and `%%` with `%`

```sql
SELECT
    s.sid AS student_id,
    u.name,
    s.cgpa,
    cs.semester
FROM student s
JOIN users u ON s.user_id = u.user_id
JOIN class_section cs ON s.section_id = cs.section_id
JOIN teacher t ON cs.advisor_id = t.teacher_id
WHERE t.teacher_id = %s
  AND (
      EXISTS (
          SELECT 1
          FROM chat_session sess
          JOIN chat_message cm ON cm.session_id = sess.session_id
          WHERE sess.student_id = s.sid
            AND cm.sender = 'User'
            AND UPPER(cm.emotion) LIKE '%%STRESS%%'
      )
      OR EXISTS (
          SELECT 1
          FROM chat_session sess
          JOIN eeg_state es ON es.session_id = sess.session_id
          WHERE sess.student_id = s.sid
            AND UPPER(es.mind_state) LIKE '%%STRESS%%'
      )
  )
ORDER BY cs.semester, u.name;
```

### 1.2 Basic List (`student_id`, `name`, `cgpa`, `semester` only) — By Advisor Name
Use this if you want to search by the advisor's name instead of `teacher_id`.

- **Python usage:** `cur.execute(query, (f"%{advisor_name}%",))` (e.g. `("%NASEER%",)`)
- **pgAdmin 4 change:** Replace `%s` with `'%NASEER%'` and `%%` with `%`

```sql
SELECT
    s.sid AS student_id,
    u.name,
    s.cgpa,
    cs.semester
FROM student s
JOIN users u ON s.user_id = u.user_id
JOIN class_section cs ON s.section_id = cs.section_id
JOIN teacher adv_t ON cs.advisor_id = adv_t.teacher_id
JOIN users adv_u ON adv_t.user_id = adv_u.user_id
WHERE adv_u.name ILIKE %s
  AND (
      EXISTS (
          SELECT 1
          FROM chat_session sess
          JOIN chat_message cm ON cm.session_id = sess.session_id
          WHERE sess.student_id = s.sid
            AND cm.sender = 'User'
            AND UPPER(cm.emotion) LIKE '%%STRESS%%'
      )
      OR EXISTS (
          SELECT 1
          FROM chat_session sess
          JOIN eeg_state es ON es.session_id = sess.session_id
          WHERE sess.student_id = s.sid
            AND UPPER(es.mind_state) LIKE '%%STRESS%%'
      )
  )
ORDER BY cs.semester, u.name;
```

### 1.3 Stressed Students Summary (with Event Count & Latest Timestamp)
Returns one row per stressed student for an advisor along with total stress events and the most recent timestamp.

- **Python usage:** `cur.execute(query, (teacher_id,))`
- **pgAdmin 4 change:** Replace `%s` with `167` (or remove the `WHERE` line for all advisors) and `%%` with `%`

```sql
SELECT
    s.sid AS student_id,
    stu_u.name AS student_name,
    s.cgpa,
    cs.semester,
    cs.section_code,
    adv_u.name AS advisor_name,
    COUNT(*) AS stress_events_count,
    MAX(ev.recorded_at) AS latest_stress_at
FROM student s
JOIN users stu_u ON s.user_id = stu_u.user_id
JOIN class_section cs ON s.section_id = cs.section_id
JOIN teacher adv_t ON cs.advisor_id = adv_t.teacher_id
JOIN users adv_u ON adv_t.user_id = adv_u.user_id
JOIN (
    SELECT
        sess.student_id,
        cm.emotion AS stress_state,
        cm.timestamp AS recorded_at
    FROM chat_message cm
    JOIN chat_session sess ON cm.session_id = sess.session_id
    WHERE cm.sender = 'User'
      AND UPPER(cm.emotion) LIKE '%%STRESS%%'

    UNION ALL

    SELECT
        sess.student_id,
        es.mind_state AS stress_state,
        es.timestamp AS recorded_at
    FROM eeg_state es
    JOIN chat_session sess ON es.session_id = sess.session_id
    WHERE UPPER(es.mind_state) LIKE '%%STRESS%%'
) ev ON ev.student_id = s.sid
WHERE adv_t.teacher_id = %s
GROUP BY s.sid, stu_u.name, s.cgpa, cs.semester, cs.section_code, adv_u.name
ORDER BY latest_stress_at DESC;
```

### 1.4 Stressed Students Detailed Event Log (`chat` vs `eeg`)
Lists every individual stress event (`Mild Stress`, `Moderate Stress`, `Severe Stress`, `STRESSED`) and its source.

- **Python usage:** `cur.execute(query, (teacher_id,))`
- **pgAdmin 4 change:** Replace `%s` with `167` and `%%` with `%`

```sql
SELECT
    s.sid AS student_id,
    stu_u.name AS student_name,
    cs.section_code,
    cs.semester,
    adv_t.teacher_id AS advisor_id,
    adv_u.name AS advisor_name,
    ev.source,
    ev.stress_state,
    ev.recorded_at
FROM student s
JOIN users stu_u ON s.user_id = stu_u.user_id
JOIN class_section cs ON s.section_id = cs.section_id
JOIN teacher adv_t ON cs.advisor_id = adv_t.teacher_id
JOIN users adv_u ON adv_t.user_id = adv_u.user_id
JOIN (
    SELECT
        sess.student_id,
        'chat' AS source,
        cm.emotion AS stress_state,
        cm.timestamp AS recorded_at
    FROM chat_message cm
    JOIN chat_session sess ON cm.session_id = sess.session_id
    WHERE cm.sender = 'User'
      AND UPPER(cm.emotion) LIKE '%%STRESS%%'

    UNION ALL

    SELECT
        sess.student_id,
        'eeg' AS source,
        es.mind_state AS stress_state,
        es.timestamp AS recorded_at
    FROM eeg_state es
    JOIN chat_session sess ON es.session_id = sess.session_id
    WHERE UPPER(es.mind_state) LIKE '%%STRESS%%'
) ev ON ev.student_id = s.sid
WHERE adv_t.teacher_id = %s
ORDER BY ev.recorded_at DESC;
```

---

## 2. Other Useful Advisor & Academic Queries

### 2.1 List All Advisors (`teacher_id`, Name, Department, Sections Count)
Useful for looking up an advisor's `teacher_id` before filtering.

- **Python usage:** `cur.execute(query)` (no parameters needed)
- **pgAdmin 4 change:** Works directly as-is

```sql
SELECT
    t.teacher_id,
    u.name AS advisor_name,
    t.department,
    COUNT(DISTINCT cs.section_id) AS advised_sections
FROM teacher t
JOIN users u ON t.user_id = u.user_id
JOIN class_section cs ON cs.advisor_id = t.teacher_id
GROUP BY t.teacher_id, u.name, t.department
ORDER BY u.name;
```

### 2.2 At-Risk Students Under an Advisor (`cgpa < 2.5`)

- **Python usage:** `cur.execute(query, (teacher_id,))`
- **pgAdmin 4 change:** Replace `%s` with `167`

```sql
SELECT
    s.sid AS student_id,
    u.name,
    s.cgpa,
    cs.semester,
    cs.section_code
FROM student s
JOIN users u ON s.user_id = u.user_id
JOIN class_section cs ON s.section_id = cs.section_id
WHERE cs.advisor_id = %s
  AND s.cgpa < 2.5
ORDER BY s.cgpa ASC;
```

### 2.3 Unresolved Failed (`F`) Courses for an Advisor's Students

- **Python usage:** `cur.execute(query, (teacher_id,))`
- **pgAdmin 4 change:** Replace `%s` with `167`

```sql
SELECT DISTINCT
    s.sid AS student_id,
    u.name,
    c.course_id,
    c.title,
    e.grade
FROM student s
JOIN users u ON s.user_id = u.user_id
JOIN class_section cs ON s.section_id = cs.section_id
JOIN enrolment e ON e.student_id = s.sid
JOIN course_offering co ON e.offering_id = co.offering_id
JOIN course c ON co.course_id = c.course_id AND co.sos = c.sos
WHERE cs.advisor_id = %s
  AND e.grade = 'F'
  AND c.course_id NOT IN (
      SELECT co2.course_id
      FROM enrolment e2
      JOIN course_offering co2 ON e2.offering_id = co2.offering_id
      WHERE e2.student_id = s.sid
        AND e2.grade IS NOT NULL
        AND e2.grade NOT IN ('F', 'W', 'I')
  )
ORDER BY u.name, c.course_id;
```

---

## 3. Subject-Wise Student Stress Tracking (Approach 1)

**Status:** Completed

**Implementation Summary:**
1. **Schema Update:** Added `course_id VARCHAR(20)` + `idx_chat_message_course_id` to `chat_message`.
2. `FYP2/services/chatbot/message_service.py` saves individual messages with `save_chat_message()` and full chat exchanges with `save_exchange()`. Both use `resolve_message_course_id()` from `FYP2/services/course_service.py` to tag student questions.
3. **Historical Backfill:** `FYP2/scripts/backfill_message_courses.py` populates `course_id` for existing messages.
4. Advisors use `GET /api/teacher/{teacher_id}/subject-stress` and `GET /api/teacher/{teacher_id}/courses` in `CourseAnalyticsView.swift`. Both require the matching teacher's bearer token and are restricted to assigned students.
5. Admins use `GET /api/teacher/subject-stress?days=30&end_date=2026-12-20` in `SubjectStressView.swift`. This requires an Admin bearer token and returns course totals only. The SQL in `get_overall_subject_stress` uses an inclusive start and an exclusive next-day boundary.

### 3.1 Schema Setup SQL — Add `course_id` Column & Index to `chat_message`
Works directly in both **pgAdmin 4** and **psql**:

```sql
ALTER TABLE chat_message
ADD COLUMN IF NOT EXISTS course_id VARCHAR(20);

CREATE INDEX IF NOT EXISTS idx_chat_message_course_id
ON chat_message (course_id);
```

### 3.2 Subject-Wise Stress Summary (How Many Students Are Stressed Per Course)
Returns every subject along with how many distinct students experienced stress about it and how many stressed messages were logged.

- **Python usage:** `cur.execute(query)`
- **pgAdmin 4 change:** Replace `%%` with `%`

```sql
SELECT
    UPPER(cm.course_id) AS course_id,
    COALESCE(c_meta.title, UPPER(cm.course_id)) AS course_title,
    COUNT(DISTINCT sess.student_id) AS stressed_students_count,
    COUNT(*) AS stress_messages_count,
    MAX(cm.timestamp) AS latest_stress_at
FROM chat_message cm
JOIN chat_session sess ON cm.session_id = sess.session_id
LEFT JOIN (
    SELECT UPPER(course_id) AS course_id, MAX(title) AS title
    FROM course
    GROUP BY UPPER(course_id)
) c_meta ON c_meta.course_id = UPPER(cm.course_id)
WHERE cm.sender = 'User'
  AND cm.course_id IS NOT NULL
  AND cm.emotion IS NOT NULL
  AND UPPER(cm.emotion) LIKE '%%STRESS%%'
GROUP BY UPPER(cm.course_id), c_meta.title
ORDER BY stressed_students_count DESC, stress_messages_count DESC;
```

### 3.3 List Stressed Students for a Specific Course (e.g. OOP `CSC-102` or FYP-II `CSC-499`)
Returns the individual students (`student_id`, `name`, `cgpa`, `semester`, `latest_emotion`, `stress_messages_count`) who are stressed about a chosen subject.

- **Python usage:** `cur.execute(query, ("CSC-102",))` (or `("CSC-499",)` for FYP-II)
- **pgAdmin 4 change:** Replace `%s` with `'CSC-102'` and `%%` with `%`

```sql
SELECT
    s.sid AS student_id,
    u.name,
    s.cgpa,
    cs.semester,
    cs.section_code,
    COUNT(*) AS stress_messages_count,
    MAX(cm.timestamp) AS latest_stress_at,
    (ARRAY_AGG(cm.emotion ORDER BY cm.timestamp DESC NULLS LAST, cm.message_id DESC))[1] AS latest_emotion
FROM chat_message cm
JOIN chat_session sess ON cm.session_id = sess.session_id
JOIN student s ON sess.student_id = s.sid
JOIN users u ON s.user_id = u.user_id
JOIN class_section cs ON s.section_id = cs.section_id
WHERE cm.sender = 'User'
  AND UPPER(cm.course_id) = UPPER(%s)
  AND cm.emotion IS NOT NULL
  AND UPPER(cm.emotion) LIKE '%%STRESS%%'
GROUP BY s.sid, u.name, s.cgpa, cs.semester, cs.section_code
ORDER BY latest_stress_at DESC;
```

### 3.4 Subject-Wise Stress for a Specific Advisor's Advisees
Filters subject-wise stress counts specifically to students advised by `teacher_id`.

- **Python usage:** `cur.execute(query, (teacher_id,))` (e.g. `(167,)`)
- **pgAdmin 4 change:** Replace `%s` with `167` and `%%` with `%`

```sql
SELECT
    UPPER(cm.course_id) AS course_id,
    COALESCE(c_meta.title, UPPER(cm.course_id)) AS course_title,
    COUNT(DISTINCT s.sid) AS stressed_students_count,
    COUNT(*) AS stress_messages_count,
    MAX(cm.timestamp) AS latest_stress_at
FROM chat_message cm
JOIN chat_session sess ON cm.session_id = sess.session_id
JOIN student s ON sess.student_id = s.sid
JOIN class_section cs ON s.section_id = cs.section_id
LEFT JOIN (
    SELECT UPPER(course_id) AS course_id, MAX(title) AS title
    FROM course
    GROUP BY UPPER(course_id)
) c_meta ON c_meta.course_id = UPPER(cm.course_id)
WHERE cs.advisor_id = %s
  AND cm.sender = 'User'
  AND cm.course_id IS NOT NULL
  AND cm.emotion IS NOT NULL
  AND UPPER(cm.emotion) LIKE '%%STRESS%%'
GROUP BY UPPER(cm.course_id), c_meta.title
ORDER BY stressed_students_count DESC, stress_messages_count DESC;
```

---

## 4. Current Table Constraints & How to Add / Remove / Edit Them

### 4.1 Live Query to Inspect All Constraints in PostgreSQL
Run this query anytime (works directly in both **pgAdmin 4** and **Python `psycopg2`**) to view every Primary Key, Foreign Key, Unique, and Check constraint:

```sql
SELECT
    conrelid::regclass AS table_name,
    conname AS constraint_name,
    CASE contype
        WHEN 'p' THEN 'PRIMARY KEY'
        WHEN 'f' THEN 'FOREIGN KEY'
        WHEN 'u' THEN 'UNIQUE'
        WHEN 'c' THEN 'CHECK'
    END AS constraint_type,
    pg_get_constraintdef(oid) AS definition
FROM pg_constraint
WHERE connamespace = 'public'::regnamespace
  AND contype IN ('p', 'f', 'u', 'c')
ORDER BY conrelid::regclass::text, contype, conname;
```

### 4.2 Currently Active Constraints on All Tables (`fyp_i`)

| Table | Constraint Name | Type | Definition |
|---|---|---|---|
| `advisor_note` | `advisor_note_pkey` | PRIMARY KEY | `PRIMARY KEY (note_id)` |
| `chat_message` | `chat_message_pkey` | PRIMARY KEY | `PRIMARY KEY (message_id)` |
| `chat_message` | `chat_message_session_id_fkey` | FOREIGN KEY | `FOREIGN KEY (session_id) REFERENCES chat_session(session_id) ON DELETE CASCADE` |
| `chat_message` | `chat_message_sender_check` | CHECK | `CHECK (sender IN ('User', 'Bot'))` |
| `chat_session` | `chat_session_pkey` | PRIMARY KEY | `PRIMARY KEY (session_id)` |
| `chat_session` | `chat_session_student_id_fkey` | FOREIGN KEY | `FOREIGN KEY (student_id) REFERENCES student(sid) ON DELETE CASCADE` |
| `class_section` | `class_section_pkey` | PRIMARY KEY | `PRIMARY KEY (section_id)` |
| `class_section` | `class_section_advisor_id_fkey` | FOREIGN KEY | `FOREIGN KEY (advisor_id) REFERENCES teacher(teacher_id) ON DELETE SET NULL` |
| `contacts` | `contacts_pkey` | PRIMARY KEY | `PRIMARY KEY (id)` |
| `course` | `course_pkey` | PRIMARY KEY | `PRIMARY KEY (course_id, sos)` |
| `course` | `fk_course_sos` | FOREIGN KEY | `FOREIGN KEY (sos) REFERENCES scheme_of_study(sos) ON DELETE CASCADE` |
| `course` | `course_credit_hours_check` | CHECK | `CHECK (credit_hours > 0)` |
| `course_offering` | `course_offering_pkey` | PRIMARY KEY | `PRIMARY KEY (offering_id)` |
| `course_offering` | `course_offering_section_id_fkey` | FOREIGN KEY | `FOREIGN KEY (section_id) REFERENCES class_section(section_id) ON DELETE CASCADE` |
| `course_offering` | `course_offering_teacher_id_fkey` | FOREIGN KEY | `FOREIGN KEY (teacher_id) REFERENCES teacher(teacher_id) ON DELETE RESTRICT` |
| `course_offering` | `fk_offering_course` | FOREIGN KEY | `FOREIGN KEY (course_id, sos) REFERENCES course(course_id, sos) ON DELETE CASCADE` |
| `course_prerequisite` | `course_prerequisite_pkey` | PRIMARY KEY | `PRIMARY KEY (course_id, prerequisite_id, sos, discipline)` |
| `course_prerequisite` | `course_prerequisite_sos_fkey` | FOREIGN KEY | `FOREIGN KEY (sos) REFERENCES scheme_of_study(sos) ON DELETE CASCADE` |
| `course_prerequisite` | `fk_prereq_course` | FOREIGN KEY | `FOREIGN KEY (course_id, sos) REFERENCES course(course_id, sos) ON DELETE CASCADE` |
| `course_prerequisite` | `fk_prereq_prerequisite` | FOREIGN KEY | `FOREIGN KEY (prerequisite_id, sos) REFERENCES course(course_id, sos) ON DELETE CASCADE` |
| `course_prerequisite` | `course_prerequisite_check` | CHECK | `CHECK (course_id <> prerequisite_id)` |
| `eeg_live_data` | `eeg_live_data_pkey` | PRIMARY KEY | `PRIMARY KEY (eeg_data_id)` |
| `eeg_state` | `eeg_state_pkey` | PRIMARY KEY | `PRIMARY KEY (eeg_state_id)` |
| `eeg_state` | `eeg_state_mind_state_check` | CHECK | `CHECK (mind_state IN ('Neutral', 'Calm', 'CALM', 'Focused', 'Mild Stress', 'Moderate Stress', 'Severe Stress', 'STRESSED'))` |
| `enrolment` | `enrolment_pkey` | PRIMARY KEY | `PRIMARY KEY (enrolment_id)` |
| `enrolment` | `enrolment_student_id_offering_id_key` | UNIQUE | `UNIQUE (student_id, offering_id)` |
| `enrolment` | `enrolment_offering_id_fkey` | FOREIGN KEY | `FOREIGN KEY (offering_id) REFERENCES course_offering(offering_id) ON DELETE CASCADE` |
| `enrolment` | `enrolment_student_id_fkey` | FOREIGN KEY | `FOREIGN KEY (student_id) REFERENCES student(sid) ON DELETE CASCADE` |
| `enrolment` | `enrolment_grade_check` | CHECK | `CHECK (grade IN ('A', 'B', 'C', 'D', 'F') OR grade IS NULL)` |
| `scheme_of_study` | `scheme_of_study_pkey` | PRIMARY KEY | `PRIMARY KEY (sos)` |
| `student` | `student_pkey` | PRIMARY KEY | `PRIMARY KEY (sid)` |
| `student` | `student_user_id_key` | UNIQUE | `UNIQUE (user_id)` |
| `student` | `fk_sos` | FOREIGN KEY | `FOREIGN KEY (sos) REFERENCES scheme_of_study(sos)` |
| `student` | `student_section_id_fkey` | FOREIGN KEY | `FOREIGN KEY (section_id) REFERENCES class_section(section_id) ON DELETE RESTRICT` |
| `student` | `student_user_id_fkey` | FOREIGN KEY | `FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE` |
| `student_notification` | `student_notification_pkey` | PRIMARY KEY | `PRIMARY KEY (notification_id)` |
| `student_notification_read` | `student_notification_read_pkey` | PRIMARY KEY | `PRIMARY KEY (read_id)` |
| `student_notification_read` | `unq_notification_student` | UNIQUE | `UNIQUE (notification_id, student_id)` |
| `student_notification_read` | `student_notification_read_notification_id_fkey` | FOREIGN KEY | `FOREIGN KEY (notification_id) REFERENCES student_notification(notification_id) ON DELETE CASCADE` |
| `student_session` | `student_session_pkey` | PRIMARY KEY | `PRIMARY KEY (session_id)` |
| `student_session` | `student_session_sid_fkey` | FOREIGN KEY | `FOREIGN KEY (sid) REFERENCES student(sid) ON DELETE CASCADE` |
| `student_session` | `student_session_status_check` | CHECK | `CHECK (status IN ('Active', 'Frozen', 'Completed'))` |
| `teacher` | `teacher_pkey` | PRIMARY KEY | `PRIMARY KEY (teacher_id)` |
| `teacher` | `teacher_user_id_key` | UNIQUE | `UNIQUE (user_id)` |
| `teacher` | `teacher_user_id_fkey` | FOREIGN KEY | `FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE` |
| `users` | `users_pkey` | PRIMARY KEY | `PRIMARY KEY (user_id)` |
| `users` | `users_email_key` | UNIQUE | `UNIQUE (email)` |
| `users` | `users_role_check` | CHECK | `CHECK (role IN ('Student', 'Teacher', 'Admin', 'Psychiatrist'))` |

---

### 4.3 How to Remove (Drop) an Existing Constraint

**Drop a `CHECK`, `FOREIGN KEY`, `UNIQUE`, or `PRIMARY KEY` constraint:**
```sql
ALTER TABLE table_name
DROP CONSTRAINT IF EXISTS constraint_name;

-- Example: Remove the grade check constraint on enrolment
ALTER TABLE enrolment
DROP CONSTRAINT IF EXISTS enrolment_grade_check;
```

**Drop a `NOT NULL` constraint from a column:**
```sql
ALTER TABLE table_name
ALTER COLUMN column_name DROP NOT NULL;

-- Example: Allow advisor_note.action_plan or emotion to accept NULL
ALTER TABLE chat_message
ALTER COLUMN emotion DROP NOT NULL;
```

*(If another table references a Primary Key / Unique constraint you are dropping, add `CASCADE` at the end: `DROP CONSTRAINT constraint_name CASCADE;` — use carefully because it also drops dependent Foreign Keys.)*

---

### 4.4 How to Add a New Constraint

**1. Add a `CHECK` constraint:**
```sql
ALTER TABLE table_name
ADD CONSTRAINT constraint_name CHECK (condition);

-- Example: Restrict cgpa between 0.00 and 4.00
ALTER TABLE student
ADD CONSTRAINT student_cgpa_range_check CHECK (cgpa >= 0.00 AND cgpa <= 4.00);
```

**2. Add a `FOREIGN KEY` constraint:**
```sql
ALTER TABLE table_name
ADD CONSTRAINT fk_name
FOREIGN KEY (column_name) REFERENCES parent_table(parent_column)
ON DELETE CASCADE;  -- Options: CASCADE, SET NULL, RESTRICT

-- Example: Link advisor_note to teacher and student
ALTER TABLE advisor_note
ADD CONSTRAINT advisor_note_teacher_fkey
FOREIGN KEY (teacher_id) REFERENCES teacher(teacher_id) ON DELETE CASCADE;
```

**3. Add a `UNIQUE` constraint:**
```sql
ALTER TABLE table_name
ADD CONSTRAINT unq_name UNIQUE (column_1, column_2);
```

**4. Add a `NOT NULL` constraint:**
```sql
ALTER TABLE table_name
ALTER COLUMN column_name SET NOT NULL;
```

---

### 4.5 How to Edit an Existing Constraint
PostgreSQL does **not** have a direct `MODIFY CONSTRAINT` command for `CHECK`, `FOREIGN KEY`, or `UNIQUE` constraints. To edit one safely without downtime, **drop and recreate it inside a transaction (`BEGIN ... COMMIT`)**:

**Example 1: Allow `'W'` (Withdraw) and `'I'` (Incomplete) grades in `enrolment_grade_check`:**
```sql
BEGIN;

ALTER TABLE enrolment
DROP CONSTRAINT IF EXISTS enrolment_grade_check;

ALTER TABLE enrolment
ADD CONSTRAINT enrolment_grade_check
CHECK (grade IN ('A', 'B', 'C', 'D', 'F', 'W', 'I') OR grade IS NULL);

COMMIT;
```

**Example 2: Add a new role (e.g. `'HOD'`) to `users_role_check`:**
```sql
BEGIN;

ALTER TABLE users
DROP CONSTRAINT IF EXISTS users_role_check;

ALTER TABLE users
ADD CONSTRAINT users_role_check
CHECK (role IN ('Student', 'Teacher', 'Admin', 'Psychiatrist', 'HOD'));

COMMIT;
```

**Tip (`NOT VALID` for large existing tables):**
If existing rows fail a new constraint and you only want to enforce it on **new/updated rows**, add `NOT VALID`:
```sql
ALTER TABLE enrolment
ADD CONSTRAINT enrolment_grade_check
CHECK (grade IN ('A', 'B', 'C', 'D', 'F', 'W', 'I') OR grade IS NULL) NOT VALID;
```
