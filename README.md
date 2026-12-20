# University AI Advisor

FastAPI backend for student records, offline voice recognition, local Ollama
advice, optional RAG, text-to-speech, and EEG tone hints.

## Where to edit

Start in `FYP2/main.py`. It starts FastAPI and registers the routes. The
SwiftUI app still uses the same `/api` URLs, JSON fields and voice stream.

| What you want to change | Where to look under `FYP2/` |
| --- | --- |
| HTTP endpoints and request or response fields | `api/` and `models/` |
| Student records, course lookups and teacher profiles | `services/student_service.py`, `course_service.py` and `teacher_service.py` |
| Recognizing a question or choosing an answer | `services/chatbot/intent_service.py` and `advisor_graph.py` |
| Answers about grades, policies or prerequisites | `services/chatbot/student_answers.py` and `course_answers.py` |
| Typed chat, shared replies and chat history | `services/chatbot/chat_service.py` and `message_service.py` |
| Local AI replies and policy search | `services/chatbot/llm_service.py`, `prompt_service.py`, `knowledge_service.py` and `knowledge/` |
| Speech recognition, voice streaming and text-to-speech | `services/voice/voice_service.py`, `tts_service.py` and `roman_urdu_service.py` |
| Trends, advice requests, course grading and stress | `services/analytics/` |
| Voice tester and trends dashboard | `static/voice_tester.html` and `static/query_trends.html` |
| Model names, shared paths, offline model calls and database connections | `core/config.py`, `core/ollama.py` and `core/database.py` |

## Running without internet

The backend runs on the Mac without an internet connection. Keep PostgreSQL
and Ollama running locally. A physical iPhone still needs a local connection
to the Mac, for example the same Wi-Fi network with no internet access.
Use the Mac's local IP address in the app.

- Install the Python packages, FFmpeg, voices and Ollama models before
  disconnecting, or transfer them from another machine.
- Set `OLLAMA_MODEL`, `OLLAMA_MODEL_ENGLISH` and `OLLAMA_MODEL_ROMAN_URDU` to
  exact names in `ollama list`. Both chat and advice classification check
  installed models before sending text. Cloud models and remote API hosts are
  rejected. A missing model leaves pending advice questions for a later retry.
- To disable cloud features on a separately started Ollama server too, start
  it with `OLLAMA_NO_CLOUD=1 ollama serve`. An already running server has its
  own environment. The backend only uses its local models.
- Put faster-whisper files, including `tokenizer.json`, in the existing
  `FYP2/model_cache` cache or set `WHISPER_MODEL` to a local model directory.
  OpenAI Whisper loads a local file such as `~/.cache/whisper/large-v3-turbo.pt`.
  If neither engine has a usable local copy, the backend can download the
  missing Whisper model once. Only model files are fetched. Transcription
  stays on the Mac. Set `ALLOW_WHISPER_DOWNLOAD=false` in `FYP2/.env` to
  disable this exception. Text chat stays available if speech cannot load.
- Policy search and topic discovery use local `nomic-embed-text`. If it is
  unavailable, they can use keyword search and TF-IDF respectively.
- The voice tester, analytics dashboard, `/docs` and `/redoc` serve their own
  assets. `FYP2/static/docs` contains Swagger UI 5.36.0 and ReDoc 2.5.4 with
  their license notices.

`setup_environment.py` is for installation and can restore a database backup.
It skips internet downloads by default. The optional `--download` flag enables
package and Ollama downloads during installation. Daily use only requires
starting the services and the API.

## Run

1. Copy `FYP2/.env.example` to `FYP2/.env` and set the local database values.
2. Start PostgreSQL and Ollama. Check that the configured models are present
   with `ollama list`.
3. Activate the project virtual environment.
4. Index the knowledge files:

   `python -m FYP2.scripts.rebuild_knowledge_base`

5. Start the API from the repository root:

   `python -m uvicorn FYP2.main:app --host 0.0.0.0 --port 8000 --reload`

The API loads the speech model once at startup. `STT_BACKEND`, `WHISPER_MODEL`,
`DEVICE` and `COMPUTE_TYPE` control recognition. If faster-whisper cannot
load, the server tries OpenAI Whisper with the same model name.

## Publishing university policies

Sign in as Admin and open **University Policies** above the overall trends.
Tap **+** to add a policy or select one to edit. Enter a descriptive title,
the approved English wording and optionally a Roman Urdu translation. Tap
**Publish** and confirm. The next question can use the updated wording.
No model training, manual reindex or server restart is required after publishing.

The editor lists student policies from `FYP2/knowledge/biit_student_policies.md`.
Internal instructions in `university_rules.md` stay outside the editor. The
server saves changes to `FYP2/knowledge/admin_policies.json` on its own disk.
Back up this file separately when moving the backend. Git ignores it.
Use the existing single-process server setup for local sessions and writes.

| Admin endpoint | Purpose |
| --- | --- |
| `GET /api/admin/policies` | Fetch current policy text, IDs and revisions |
| `POST /api/admin/policies` | Add a title, content and optional roman_urdu text |
| `PUT /api/admin/policies/{id}` | Publish the complete replacement with its current revision |

All three endpoints require the signed-in Admin's bearer token. Titles are
limited to 120 characters and each language to 1,500 characters. Duplicate
titles or outdated revisions return HTTP 409. Refresh before retrying an edit.

After each successful publish, the backend starts a background update using
local `nomic-embed-text` and ChromaDB. The app receives the saved policy
without waiting for the model. Only new or changed sections need embeddings.
Chat can use the published text immediately, including while indexing is in
progress. If Ollama is unavailable, search uses the local text and retries
indexing on a later search or publish. Editing a policy
changes what the chatbot can quote. Academic records, eligibility calculations
and advisor risk thresholds are managed separately.

## Chat history titles

When the student opens Chat History, `GET /api/student/{student_id}/chat-sessions`
uses the first saved student message or voice transcript as the title for
untitled chats. It skips bot messages, blank text and failed transcriptions.
Long titles are shortened to 60 characters. Empty sessions keep
`New Advisor Session` and custom titles stay unchanged.

This works for existing chats too. The title is computed for student history
so private message text stays out of the title field used by staff reports.

## Live voice response

`POST /api/{session_id}/voice` accepts multipart fields:

- `audio_file`: recorded audio
- `emotion`: optional EEG state
- `stream`: set to `true` for newline-delimited JSON events

Streaming event order:

1. `status`
2. `transcript`
3. `reply_start`
4. one or more `token` events
5. `reply_complete`
6. `complete`

Clients that omit `stream=true` continue receiving the original single JSON
response.

English and Roman Urdu replies use the configured language models. Chat uses
the student's saved voice when present. Otherwise the usual defaults are
Samantha for English and Lekha for Roman Urdu. The app adds its `/api` base
to chat audio paths such as `/static/audio/bot_<id>.wav`.

## Teacher grading by course

The student profile uses `GET /api/teacher/courses` to list course codes and
titles from the database. Each code appears once. Courses with an active
teacher appear first and have `is_active` set to true.

Use `GET /api/teacher/courses/{course_id}/strictness` without opening a chat.

```sh
curl http://localhost:8000/api/teacher/courses/CSC-102/strictness
```

The response contains the course ID, title and active teachers with their
sections, grade counts, rates and estimated `strictness_level`. An unknown ID
returns HTTP 404. A known course without active teachers returns `teachers: []`.
In chat, “How strict are the OOP teachers?” gives the same comparison.
“How strict are my teachers?” shows only the student's current subjects and
assigned teachers, using ungraded enrolments in their active session.

### How to read the estimate

The comparison uses completed grades for **one course at a time**. The
service estimates each student's earlier GPA from credit-weighted A, B, C,
D and F grades (4, 3, 2, 1 and 0 points). All prior attempts count. The
semester being evaluated and later semesters are excluded. This estimate
can differ from the university's official CGPA.

Students are grouped by earlier GPA, with boundaries at 2.0, 2.5, 3.0 and 3.5.
The service compares the teacher's combined D/F rate (`observed_df_rate`)
with other teachers' rates for that course, weighted to match the teacher's
mix of GPA groups (`expected_df_rate`). For example, 22% versus 15% gives
`difference_pp` of +7 percentage points and a level of **Higher**.

### Grade history

The teacher card and chat show the number of completed grades, the overall
D/F percentage and all five letter-grade percentages. The API returns these
as `total_graded`, `df_rate`, `a_rate`, `b_rate`, `c_rate`, `d_rate` and `f_rate`.
They include every completed attempt for this teacher and course, including
students with no earlier GPA. The combined D/F percentage is calculated
from counts before rounding. Individual percentages can add up to slightly
more or less than 100% after rounding.

For example, 14 D grades and no F grades out of 127 completed attempts
give an overall D/F rate of 11%. If there is no valid comparison, students
see this history without a strictness rating. If there are no completed
grades, the percentages are null and students see “No completed grades yet.”

### API comparison levels

| Level | Rule |
| --- | --- |
| Higher | At least 5 percentage points above the comparison rate |
| Typical | Less than 5 percentage points in either direction |
| Lower | At least 5 percentage points below the comparison rate |
| Insufficient data | Too few comparable grades to assign a level |

Each matched GPA group needs at least 5 grades from other teachers. The
comparison needs at least 20 grades on each side and must cover at least
half the teacher's graded attempts for that subject. Otherwise the comparison
rates and difference are null. The API keeps `Insufficient data` in
`strictness_level` for existing clients. The thresholds are defined in
`FYP2/core/config.py` and applied in `FYP2/services/analytics/strictness_service.py`.
The levels describe historical outcomes
and cannot establish why students received those grades.

## Stress by subject

Sign in as Admin and open **Stress by Subject** below **University Policies**.
The report starts with the time period from Overall Question Trends. Select
7, 30 or 90 days and an inclusive end date. Switch between **Students** and
**Messages** to compare up to six subjects with the highest counts. The list
below the chart includes every subject with matching messages.

Only student messages with a course ID and a stress label count. A student
with four matching messages for one course contributes one student and four
messages to that course. The same student can appear in several courses.
These counts describe chat activity. They cannot establish that a subject
caused stress or determine the share of enrolled students affected.

| Request | Access and result |
| --- | --- |
| `GET /api/teacher/subject-stress?days=30&end_date=2026-12-20` | Admin only. Course ID, title, distinct student count and message count across all students, including those without an advisor. |
| `GET /api/teacher/{teacher_id}/subject-stress` | Signed-in advisor only. All-time counts and student details for their assigned sections. |
| `GET /api/teacher/{teacher_id}/courses` | Signed-in advisor only. Course analytics and the existing stress counts for their assigned sections. |

Send the login response's `advisor_token` as a Bearer token on these requests.
The Admin endpoint defaults to 30 days ending today. The advisor endpoint
accepts an optional `course_id`. The default scope is `advisees`, and `taught`
further narrows that group to courses taught by the advisor. Requests for
`scope=all` or `scope=overall` on the advisor detail endpoint are rejected.

## Advisor question trends

In the iOS app, open **Advisor Portal → Question Trends**. The report covers all
sections assigned to the signed-in advisor. Choose 7, 30 or 90 days and an end
date. Expand a topic to see its daily counts and question types. The Suggestive
tab lists advice requests, newest first, with an optional topic filter.

An **Admin** login opens the same SwiftUI screen with `QuestionTrendsView(scope: .overall)`.
It covers all students, including those without an assigned advisor. Admins can
see counts and read masked questions in the Suggestive tab. The teacher
dashboard uses `QuestionTrendsView()`, which defaults to `.advisees`.

| Scope | Request | Access |
| --- | --- | --- |
| `advisees` (default) | `GET /api/teacher/{teacher_id}/query-trends?scope=advisees` | Existing advisor report |
| `overall` | `GET /api/teacher/query-trends?scope=overall` | Admin bearer token required |

Both scopes accept the same `days` and `end_date`. The response includes
`scope` and sets `teacher_id` to null for overall reports. An Admin can also
use `scope=overall` on the existing teacher URL. That scope ignores the URL's
teacher ID and returns the same university-wide totals.

Open [the dashboard for advisor 167](http://localhost:8000/api/teacher/167/query-trends/dashboard)
with the backend running. Replace 167 with the advisor's teacher ID. Choose
7, 30 or 90 days and an end date, then select a topic to see its daily counts.

The same data is available from
`GET /api/teacher/{teacher_id}/query-trends?days=30&end_date=2026-12-18`.
The API accepts 1–365 days and defaults to 30 days ending today. It compares
the selected dates with the preceding period of the same length. When there
are no earlier questions, `change_percent` is null and the dashboard shows
“New”. Each topic's `daily_counts` follows the response's `dates` array.

The report counts student messages from the advisor's currently assigned
sections. A student asking five questions counts once in the student total.
Bot replies, greetings, acknowledgements and recognized off-topic messages
are excluded. Stress counts use the recorded message emotion. The response
contains aggregates only. The existing advisee route takes an advisor ID in the
URL. Limit the existing advisor reports to a trusted environment.

### How the topics are assigned

1. Text and voice messages get an immediate topic from the existing advisor
   classifier and extra policy wording rules. Unmatched messages get `other`.
2. At startup and every seven days while the server runs, a separate process
   groups the unmatched questions for each advisor. It needs at least six
   distinct cleaned phrasings. It uses local Ollama `nomic-embed-text` embeddings
   and K-Means, with TF-IDF as a fallback when Ollama is unavailable.
3. A repeated keyword shared by distinct phrases within a cluster supplies a
   suggested label. Questions without a shared keyword remain in Other.
   Suggestions are estimates. The job preserves previously saved labels.

The app prepares `Chat_Message.topic` and `Chat_Message.discovered_topic` at
startup and labels any missing history. To refresh manually from the project
root, run these commands in the project environment.

```sh
python -m FYP2.scripts.backfill_message_topics
python -m FYP2.scripts.discover_topics
```

### Advice-seeking questions

The dashboard and API also show how many questions ask for a recommendation.
For example, “Should I freeze my semester?” seeks advice. “What is the
semester freeze policy?” asks for information. Both keep their original topic.

| API count | `Chat_Message.is_suggestive` | Meaning |
| --- | --- | --- |
| `suggestive_questions` | true | Requests advice or help making a decision |
| `informational_questions` | false | Asks for facts, rules or instructions |
| `pending_questions` | null | Eligible question awaiting a valid model result |

The iOS app fetches questions when the Suggestive tab opens. Both lists use the
same `days` and `end_date` filters as the charts. They include only student
questions already classified as requests for advice.

| Role | Request | Fields returned |
| --- | --- | --- |
| Admin | `GET /api/teacher/suggestive-questions` | Topic and masked text for all sections, including unassigned students |
| Assigned advisor | `GET /api/teacher/{teacher_id}/suggestive-questions` | Topic, masked text and the author's `student_id` from the chat session |

An advisor can tap the student ID to log a note or invite the student to a meeting.
Opening a form leaves the question out of the draft. Saving an advisory note
records it in the database and attempts to notify the student with a preview
and the action plan. Meeting invitations go to the student's in-app inbox
when the advisor taps Send.

Teacher and Admin logins return an `advisor_token`. Pass it as a Bearer token
in the Authorization header for question text or overall trends. Teacher notes
(`POST /api/teacher/advisory-notes`) and targeted teacher notifications
(`POST /api/notifications`) also require the token. The backend rechecks the
advisor's assignment before each follow-up. The app keeps the token in memory,
clears it on logout and calls `POST /api/auth/logout` to revoke it. The local
server stores sessions in one process for up to eight hours. Log in again
after a server restart or expiration. Use a trusted
local connection for testing and HTTPS when deploying.

The server masks registered student names and IDs and common contact details
inside the text. Treat questions as sensitive. Misspellings, nicknames and
details about a personal situation can still identify someone.

FastAPI adds the column on startup. A background worker checks for pending
student questions every 15 seconds when idle. It processes up to 10 distinct
messages per batch using `OLLAMA_MODEL` at `127.0.0.1:11434`. It sends only the
question text and the classification instructions. No extra training is needed.
Bot replies and excluded messages stay unclassified and outside these counts.

If Ollama is unavailable, the worker retries after a minute. Refresh the
dashboard with **Update** to see the latest counts. Labels are model estimates,
especially when distinguishing permission from advice or interpreting short
follow-up messages without their conversation history.

## Tests

Run offline checks for local URLs, blocked cloud models, speech files and API documentation.

`python -m unittest discover -s tests -p test_offline.py -v`

Run the SwiftUI chat and audio checks without starting the server or connecting
to PostgreSQL.

`python -m unittest discover -s tests -p test_swift_contract.py -v`

The full suite also reads local advisor assignments. Notification tests use
temporary tables that disappear when the test connection closes.

`python -m unittest discover -s tests -v`

Run the clustering checks separately to isolate the OpenMP libraries used by
scikit-learn and PyTorch on Intel Macs.

`python -m unittest discover -s tests -p cluster_checks.py -v`

## Security

The local `.env`, generated audio, and Chroma database are ignored by Git.
Rotate any database password that was previously committed because removing it
from the current source does not remove it from Git history.
