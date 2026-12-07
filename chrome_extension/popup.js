const assistantUrl = "http://127.0.0.1:8765/";
const statusElement = document.getElementById("status");
const shareButton = document.getElementById("share");
const forgetButton = document.getElementById("forget");

async function updateStatus() {
  try {
    const response = await fetch(`${assistantUrl}api/browser/status`);
    if (!response.ok) throw new Error("The local assistant is unavailable.");
    const result = await response.json();
    statusElement.textContent = result.attached
      ? `Attached: ${result.attached.title}`
      : "No Chrome tab is attached.";
  } catch (error) {
    statusElement.textContent = `${error.message} Start Offline AI Assistant first.`;
  }
}

shareButton.addEventListener("click", async () => {
  shareButton.disabled = true;
  statusElement.textContent = "Reading this tab and sharing it locally…";
  try {
    const [tab] = await chrome.tabs.query({active: true, currentWindow: true});
    if (!tab?.id || !/^https?:\/\//i.test(tab.url || "")) {
      throw new Error("Open a normal HTTP or HTTPS page before sharing a tab.");
    }
    const [injected] = await chrome.scripting.executeScript({
      target: {tabId: tab.id},
      func: () => {
        const text = document.body?.innerText || "";
        return {
          title: document.title || location.hostname || "Untitled tab",
          url: location.href,
          text: text.slice(0, 20_000),
          truncated: text.length > 20_000
        };
      }
    });
    const response = await fetch(`${assistantUrl}api/browser/attach`, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(injected.result)
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Could not share this tab.");
    statusElement.textContent = `Attached: ${result.title}${result.truncated ? " (text shortened)" : ""}. Switch to chat and choose Selected Chrome tab.`;
  } catch (error) {
    statusElement.textContent = error.message;
  } finally {
    shareButton.disabled = false;
  }
});

forgetButton.addEventListener("click", async () => {
  forgetButton.disabled = true;
  try {
    const response = await fetch(`${assistantUrl}api/browser/detach`, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: "{}"
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Could not detach the tab.");
    statusElement.textContent = "The attached tab was forgotten.";
  } catch (error) {
    statusElement.textContent = error.message;
  } finally {
    forgetButton.disabled = false;
  }
});

document.getElementById("open").addEventListener("click", () => {
  chrome.tabs.create({url: assistantUrl});
});

updateStatus();
