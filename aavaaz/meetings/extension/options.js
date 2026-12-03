const find = (id) => document.getElementById(id);
const status = find("status");

function baseUrl(value) {
  const url = new URL(value);
  const local = ["localhost", "127.0.0.1", "[::1]"].includes(url.hostname);
  // tailscale and headscale addresses are in 100.64.0.0/10, and wireguard encrypts their traffic
  const tailnet = /^100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+$/.test(url.hostname);
  if (url.protocol !== "https:" && !((local || tailnet) && url.protocol === "http:")) {
    throw new Error("Use an HTTPS meetings URL, or HTTP on localhost or a tailnet address.");
  }
  if (url.pathname !== "/" || url.search || url.hash || url.username || url.password) {
    throw new Error("Enter only the Aavaaz address, such as https://meetings.example.com, not a meeting link.");
  }
  return url;
}

async function revokeDevice({ origin, deviceToken }) {
  if (origin && deviceToken) {
    const response = await fetch(new URL("/api/device", origin), {
      method: "DELETE",
      headers: { Authorization: `Bearer ${deviceToken}` },
    });
    if (!response.ok && response.status !== 401) throw new Error("Could not revoke this browser.");
  }
}

find("pairing").onsubmit = async (event) => {
  event.preventDefault();
  find("pair").disabled = true;
  try {
    const url = baseUrl(find("origin").value.trim());
    const origins = [`${url.protocol}//${url.hostname}/*`];
    if (!await chrome.permissions.request({ origins })) {
      throw new Error("Allow access to your Aavaaz server.");
    }
    const previous = await chrome.storage.local.get(["origin", "deviceToken"]);
    const response = await fetch(new URL("/api/device", url), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ code: find("code").value.trim() }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(typeof result.detail === "string" ? result.detail : "Pairing failed.");
    await chrome.storage.local.set({ origin: url.origin, deviceToken: result.token });
    find("code").value = "";
    status.textContent = "Browser paired. Enable the microphone before starting a meeting.";
    try {
      await revokeDevice(previous);
    } catch {
      status.textContent += " The previous pairing could not be revoked.";
    }
  } catch (error) {
    status.textContent = error.message;
  } finally {
    find("pair").disabled = false;
  }
};

find("microphone").onclick = async () => {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    stream.getTracks().forEach((track) => track.stop());
    status.textContent = "Microphone ready.";
  } catch {
    status.textContent = "Microphone access was denied. Check this extension’s microphone permission.";
  }
};

find("disconnect").onclick = async () => {
  try {
    await revokeDevice(await chrome.storage.local.get(["origin", "deviceToken"]));
    await chrome.storage.local.remove(["origin", "deviceToken"]);
    status.textContent = "Browser disconnected.";
  } catch (error) {
    status.textContent = error.message;
  }
};

const stored = await chrome.storage.local.get(["origin", "deviceToken"]);
find("origin").value = stored.origin ?? "";
if (stored.deviceToken) status.textContent = "This browser is paired.";
