"use client";

import { useState } from "react";
import { useAuth } from "@/lib/auth";

const meetingsUrl = process.env.NEXT_PUBLIC_MEETINGS_URL;

export default function MeetingNotesSignIn() {
  const { user, loading, getToken } = useAuth();
  const [opening, setOpening] = useState(false);
  const [error, setError] = useState("");

  async function openNotes() {
    if (!meetingsUrl) return;
    const query = new URLSearchParams(window.location.search);
    const state = query.get("state");
    if (!state) {
      window.location.assign(new URL("/sign-in", meetingsUrl));
      return;
    }
    if (!user) {
      const next = window.location.pathname + window.location.search;
      window.location.assign(`/login/?next=${encodeURIComponent(next)}`);
      return;
    }

    setOpening(true);
    setError("");
    try {
      const token = await getToken();
      if (!token) throw new Error("Your Aavaaz session expired. Sign in again.");
      const meeting = query.get("meeting");
      if (meeting && !/^[\w-]{16}$/.test(meeting)) {
        throw new Error("Invalid meeting link.");
      }
      const response = await fetch(new URL("/api/login", meetingsUrl), {
        method: "POST",
        headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
        body: JSON.stringify({ code: state }),
      });
      if (!response.ok) throw new Error("Could not sign in to the meeting notes service.");
      const { code } = await response.json();
      const url = new URL(meeting ? `/m/${meeting}` : "/", meetingsUrl);
      if (query.has("present")) url.searchParams.set("present", "1");
      url.hash = new URLSearchParams({ login: code }).toString();
      window.location.assign(url);
    } catch (error) {
      setError(error instanceof Error ? error.message : "Could not open meeting notes.");
      setOpening(false);
    }
  }

  return (
    <main className="mx-auto max-w-md space-y-4 p-8">
      <h1 className="text-2xl font-semibold">Aavaaz Meeting Notes</h1>
      {error && <p role="alert">{error}</p>}
      {meetingsUrl ? (
        <button
          className="rounded-md bg-primary px-4 py-2 text-primary-foreground disabled:opacity-50"
          disabled={loading || opening}
          onClick={openNotes}
        >
          {opening ? "Opening…" : user ? "Open meeting notes" : "Sign in to Aavaaz"}
        </button>
      ) : (
        <p>Meeting notes are unavailable on this dashboard.</p>
      )}
    </main>
  );
}
