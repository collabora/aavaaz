const element = (id) => document.getElementById(id);
const meeting = window.location.pathname.split("/")[2];
const meetingApi = meeting ? `/api/meetings/${encodeURIComponent(meeting)}` : null;
const presentation = new URLSearchParams(window.location.search).has("present");
const status = element("status");
const feedback = element("feedback");
let dashboardLogin = false;
let renderedNotes = "";
let renderedTranscript = "";
let refreshTimer;

async function request(url, method = "GET", body, headers = {}) {
  const options = { method, headers };
  if (body !== undefined) {
    options.body = JSON.stringify(body);
    options.headers["Content-Type"] = "application/json";
  }
  const response = await fetch(url, options);
  if (response.status === 204) return null;
  const result = await response.json();
  if (!response.ok) {
    const error = new Error(typeof result.detail === "string" ? result.detail : "Request failed");
    error.status = response.status;
    throw error;
  }
  return result;
}

function signIn() {
  element("sign-in").hidden = false;
  if (dashboardLogin) {
    const href = new URL("/sign-in", window.location.origin);
    if (meeting) href.searchParams.set("meeting", meeting);
    if (presentation) href.searchParams.set("present", "1");
    element("dashboard-login").href = href;
    element("dashboard-login").hidden = false;
    element("link-login").hidden = true;
  }
}

function item(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}

function timestamp(seconds) {
  if (seconds == null) return "";
  const whole = Math.floor(seconds);
  const minutes = Math.floor(whole / 60);
  return `${minutes}:${String(whole % 60).padStart(2, "0")}`;
}

function renderNotes(notes) {
  const next = JSON.stringify(notes);
  if (renderedNotes === next) return;
  renderedNotes = next;
  const article = element("notes");
  article.replaceChildren();
  article.hidden = !notes;
  if (!notes) return;
  if (notes.summary) {
    const section = document.createElement("section");
    section.append(item("h2", "Summary"), item("p", notes.summary));
    article.append(section);
  }

  for (const [label, entries] of [
    ["Decisions", notes.decisions],
    ["Action items", notes.action_items],
    ["Open questions", notes.open_questions],
  ]) {
    if (!entries.length) continue;
    const section = document.createElement("section");
    const list = document.createElement("ul");
    for (const entry of entries) {
      const row = item("li", entry.text);
      const details = [entry.owner, entry.due_date, timestamp(entry.timestamp)].filter(Boolean);
      if (details.length) row.append(item("small", ` · ${details.join(" · ")}`));
      list.append(row);
    }
    section.append(item("h2", label), list);
    article.append(section);
  }
}

function renderTranscript(lines) {
  const next = JSON.stringify(lines);
  if (renderedTranscript === next) return;
  renderedTranscript = next;
  const list = element("transcript-lines");
  list.replaceChildren();
  for (const line of lines) {
    const row = item("li", line.text);
    row.prepend(item("small", `${timestamp(line.start)}  `));
    list.append(row);
  }
  element("transcript").hidden = !lines.length;
}

async function refresh() {
  clearTimeout(refreshTimer);
  try {
    const data = await request(meetingApi);
    element("sign-in").hidden = true;
    element("title").textContent = data.title;
    document.title = `${data.title} · Aavaaz`;
    element("owner").hidden = !data.owner || presentation;
    element("retry").hidden = !data.error || data.status === "live" || data.generating;
    element("stop-meeting").hidden = data.status !== "live";
    element("delete-meeting").hidden = data.status === "live";
    renderNotes(data.notes);
    renderTranscript(data.transcript);
    if (data.status === "live") {
      status.textContent = data.notes ? "Live notes" : "Live · waiting for the first notes";
    } else if (data.generating) {
      status.textContent = "Preparing the final recap…";
    } else if (data.status === "interrupted") {
      status.textContent = `Capture ended early · ${data.end_reason}`;
    } else if (data.error && data.notes) {
      status.textContent = "Draft notes";
    } else {
      status.textContent = data.notes ? "Final recap" : "Meeting ended · no notes available";
    }
    if (data.error) status.textContent += ` · ${data.error}`;
    refreshTimer = setTimeout(refresh, data.status === "live" || data.generating ? 2000 : 15000);
  } catch (error) {
    status.textContent = error.message;
    if ([401, 403, 404].includes(error.status)) {
      renderNotes(null);
      renderTranscript([]);
      element("title").textContent = "Meeting notes";
      element("owner").hidden = true;
      if (error.status === 401) signIn();
    } else {
      refreshTimer = setTimeout(refresh, 4000);
    }
  }
}

function action(button, fn) {
  return async (event) => {
    event.preventDefault();
    button.disabled = true;
    feedback.textContent = "";
    try {
      await fn();
    } catch (error) {
      if (element("owner").hidden) status.textContent = error.message;
      else feedback.textContent = error.message;
    } finally {
      button.disabled = false;
    }
  };
}

async function login(code) {
  await request("/api/session", "POST", { code });
}

const MEETING_STATUS_LABELS = { live: "live now", complete: "finished", interrupted: "ended early" };

async function stopMeeting(id) {
  await request(`/api/meetings/${encodeURIComponent(id)}/stop`, "POST");
}

async function deleteMeeting(id, title) {
  if (!window.confirm(`Delete "${title}"? Its notes and transcript are removed for everyone.`)) return false;
  await request(`/api/meetings/${encodeURIComponent(id)}`, "DELETE");
  return true;
}

async function loadMeetings() {
  clearTimeout(refreshTimer);
  const meetings = await request("/api/meetings");
  element("sign-in").hidden = true;
  element("meetings").hidden = false;
  status.textContent = "";
  const list = element("meeting-list");
  list.replaceChildren();
  for (const entry of meetings) {
    const row = document.createElement("li");
    const link = item("a", entry.title);
    link.href = `/m/${entry.id}`;
    row.append(link, item("small", ` · ${MEETING_STATUS_LABELS[entry.status]} `));
    const live = entry.status === "live";
    const button = item("button", live ? "Stop" : "Delete");
    button.className = "secondary";
    button.onclick = action(button, async () => {
      if (live) await stopMeeting(entry.id);
      else if (!(await deleteMeeting(entry.id, entry.title))) return;
      await loadMeetings();
    });
    row.append(button);
    list.append(row);
  }
  element("empty").hidden = meetings.length > 0;
  if (meetings.some((entry) => entry.status === "live")) refreshTimer = setTimeout(loadMeetings, 3000);
}

element("pair").onclick = action(element("pair"), async () => {
  const { code } = await request("/api/pair", "POST");
  element("pair-code").value = code;
  element("pair-result").hidden = false;
});

element("create-attendee-link").onclick = action(element("create-attendee-link"), async () => {
  element("attendee-link").value = (await request(`${meetingApi}/attendee-links`, "POST")).url;
  element("attendee-result").hidden = false;
});

for (const [button, input] of [
  ["copy-code", "pair-code"],
  ["copy-attendee-link", "attendee-link"],
]) {
  const label = element(button).textContent;
  element(button).onclick = action(element(button), async () => {
    element(input).select();
    // navigator.clipboard is missing on plain http pages, execCommand copy works on both
    if (!document.execCommand("copy")) throw new Error("Copy failed. Select the text and copy it.");
    element(button).textContent = "Copied";
    setTimeout(() => {
      element(button).textContent = label;
    }, 1500);
  });
}

element("revoke-attendee-links").onclick = action(element("revoke-attendee-links"), async () => {
  await request(`${meetingApi}/attendee-links`, "DELETE");
  element("attendee-result").hidden = true;
  feedback.textContent = "Attendee links revoked. Everyone who opened one has lost access.";
});

element("retry").onclick = action(element("retry"), async () => {
  await request(`${meetingApi}/retry`, "POST");
  await refresh();
});

element("stop-meeting").onclick = action(element("stop-meeting"), async () => {
  await stopMeeting(meeting);
  await refresh();
});

element("delete-meeting").onclick = action(element("delete-meeting"), async () => {
  if (await deleteMeeting(meeting, element("title").textContent)) window.location.assign("/");
});

element("logout").onclick = action(element("logout"), async () => {
  await request("/api/session", "DELETE");
  window.location.reload();
});

async function start() {
  const config = await request("/api/config");
  dashboardLogin = config.dashboard_login;
  const fragment = new URLSearchParams(window.location.hash.slice(1));
  if (["login", "sign-in", "access"].some((key) => fragment.has(key))) {
    history.replaceState(null, "", window.location.pathname + window.location.search);
  }
  if (fragment.has("login")) await login(fragment.get("login"));
  if (fragment.has("sign-in")) await request("/api/sign-in-link", "POST", { code: fragment.get("sign-in") });
  if (fragment.has("access") && meeting) {
    await request(`${meetingApi}/attendee`, "POST", { code: fragment.get("access") });
  }
  if (meeting) {
    document.body.classList.toggle("presentation", presentation);
    element("present").href = window.location.pathname + "?present=1";
    await refresh();
  } else {
    await loadMeetings();
  }
}

start().catch((error) => {
  status.textContent = error.message;
  if (error.status === 401) signIn();
});
