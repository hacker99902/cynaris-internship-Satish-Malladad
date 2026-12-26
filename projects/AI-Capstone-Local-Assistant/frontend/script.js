const API_URL = window.location.origin;
// --------------------------------------------------
// DOM Elements
// --------------------------------------------------

const form = document.getElementById("chat-form");
const input = document.getElementById("message-input");
const messages = document.getElementById("messages");
const welcome = document.getElementById("welcome");
const sendButton = document.getElementById("send-button");
const newChatButton = document.getElementById("new-chat");

let conversationId = null;


// --------------------------------------------------
// Conversation History Sidebar
// --------------------------------------------------

const historySection = document.createElement("div");
historySection.className = "history-section";

const historyHeading = document.createElement("h3");
historyHeading.className = "history-heading";
historyHeading.textContent = "Recent Conversations";

const conversationList = document.createElement("div");
conversationList.id = "conversation-list";
conversationList.className = "conversation-list";

historySection.appendChild(historyHeading);
historySection.appendChild(conversationList);

newChatButton.insertAdjacentElement("afterend", historySection);


// --------------------------------------------------
// Markdown Rendering
// --------------------------------------------------

function renderMessageContent(bubble, role, content) {

    if (
        role === "assistant" &&
        window.marked &&
        window.DOMPurify
    ) {
        const parsedHTML = window.marked.parse(content);

        bubble.innerHTML = window.DOMPurify.sanitize(
            parsedHTML,
            {
                USE_PROFILES: { html: true }
            }
        );

    } else {
        bubble.textContent = content;
    }
}


// --------------------------------------------------
// Display a Message
// --------------------------------------------------

function addMessage(role, content) {

    welcome.style.display = "none";

    const message = document.createElement("div");
    message.className = `message ${role}`;

    if (role === "assistant") {

        const avatar = document.createElement("div");
        avatar.className = "message-avatar";
        avatar.textContent = "✦";

        message.appendChild(avatar);
    }

    const bubble = document.createElement("div");
    bubble.className = "message-content";

    renderMessageContent(bubble, role, content);

    message.appendChild(bubble);

    if (role === "user") {

        const avatar = document.createElement("div");
        avatar.className = "message-avatar";
        avatar.textContent = "You";

        message.appendChild(avatar);
    }

    messages.appendChild(message);

    const chatContainer = document.getElementById("chat-container");
    chatContainer.scrollTop = chatContainer.scrollHeight;

    return message;
}


// --------------------------------------------------
// Rename Conversation
// --------------------------------------------------

async function renameConversation(id, currentTitle) {

    const newTitle = prompt(
        "Enter a new conversation title:",
        currentTitle
    );

    if (newTitle === null) return;

    const title = newTitle.trim();

    if (!title) {
        alert("Conversation title cannot be empty.");
        return;
    }

    if (title.length > 100) {
        alert("Title cannot exceed 100 characters.");
        return;
    }

    try {

        const response = await fetch(
            `${API_URL}/conversations/${id}`,
            {
                method: "PUT",
                headers: {
                    "Content-Type": "application/json",
                },
                body: JSON.stringify({
                    title: title
                }),
            }
        );

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.detail || "Unable to rename conversation."
            );
        }

        await loadConversations();

    } catch (error) {

        alert(`Rename failed: ${error.message}`);
    }
}


// --------------------------------------------------
// Delete Conversation
// --------------------------------------------------

async function deleteConversation(id, title) {

    const confirmed = confirm(
        `Are you sure you want to delete "${title}"?\n\nThis will permanently delete its messages too.`
    );

    if (!confirmed) return;

    try {

        const response = await fetch(
            `${API_URL}/conversations/${id}`,
            {
                method: "DELETE",
            }
        );

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.detail || "Unable to delete conversation."
            );
        }

        // If the deleted conversation is currently open,
        // reset the chat screen.
        if (conversationId === id) {

            conversationId = null;
            messages.innerHTML = "";
            welcome.style.display = "block";
        }

        await loadConversations();

        input.focus();

    } catch (error) {

        alert(`Delete failed: ${error.message}`);
    }
}


// --------------------------------------------------
// Load All Conversations
// --------------------------------------------------

async function loadConversations() {

    try {

        const response = await fetch(`${API_URL}/conversations`);

        if (!response.ok) {
            throw new Error("Unable to load conversations.");
        }

        const data = await response.json();

        conversationList.innerHTML = "";

        if (!data.conversations || data.conversations.length === 0) {

            const emptyMessage = document.createElement("p");
            emptyMessage.className = "empty-history";
            emptyMessage.textContent = "No previous chats yet.";

            conversationList.appendChild(emptyMessage);

            return;
        }

        data.conversations.forEach((conversation) => {

            // One row per conversation
            const row = document.createElement("div");
            row.className = "conversation-row";

            if (conversation.id === conversationId) {
                row.classList.add("active");
            }

            // Open conversation button
            const openButton = document.createElement("button");

            openButton.className = "conversation-item";
            openButton.textContent = conversation.title;
            openButton.title = conversation.title;

            openButton.addEventListener("click", () => {
                openConversation(conversation.id);
            });

            // Rename button
            const renameButton = document.createElement("button");

            renameButton.className = "conversation-action rename-action";
            renameButton.textContent = "✎";
            renameButton.title = "Rename conversation";
            renameButton.setAttribute(
                "aria-label",
                `Rename ${conversation.title}`
            );

            renameButton.addEventListener("click", (event) => {
                event.stopPropagation();

                renameConversation(
                    conversation.id,
                    conversation.title
                );
            });

            // Delete button
            const deleteButton = document.createElement("button");

            deleteButton.className = "conversation-action delete-action";
            deleteButton.textContent = "×";
            deleteButton.title = "Delete conversation";
            deleteButton.setAttribute(
                "aria-label",
                `Delete ${conversation.title}`
            );

            deleteButton.addEventListener("click", (event) => {
                event.stopPropagation();

                deleteConversation(
                    conversation.id,
                    conversation.title
                );
            });

            row.appendChild(openButton);
            row.appendChild(renameButton);
            row.appendChild(deleteButton);

            conversationList.appendChild(row);
        });

    } catch (error) {

        console.error("Conversation history error:", error);

        conversationList.innerHTML = "";

        const errorMessage = document.createElement("p");
        errorMessage.className = "empty-history";
        errorMessage.textContent = "Unable to load chat history.";

        conversationList.appendChild(errorMessage);
    }
}


// --------------------------------------------------
// Open an Existing Conversation
// --------------------------------------------------

async function openConversation(id) {

    try {

        const response = await fetch(
            `${API_URL}/conversations/${id}/messages`
        );

        if (!response.ok) {
            throw new Error("Unable to open conversation.");
        }

        const data = await response.json();

        conversationId = id;

        messages.innerHTML = "";
        welcome.style.display = "none";

        data.messages.forEach((message) => {

            addMessage(
                message.role,
                message.content
            );
        });

        await loadConversations();

        input.focus();

    } catch (error) {

        alert(`Could not open conversation: ${error.message}`);
    }
}


// --------------------------------------------------
// Send a Message
// --------------------------------------------------

async function sendMessage(message) {

    if (!message.trim()) return;

    addMessage("user", message);

    input.value = "";
    input.style.height = "auto";

    sendButton.disabled = true;

    const loading = addMessage("assistant", "Thinking...");

    const payload = {
        message: message,
    };

    if (conversationId !== null) {
        payload.conversation_id = conversationId;
    }

    try {

        const response = await fetch(`${API_URL}/chat`, {

            method: "POST",

            headers: {
                "Content-Type": "application/json",
            },

            body: JSON.stringify(payload),
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.detail || "Something went wrong."
            );
        }

        conversationId = data.conversation_id;

        const responseBubble = loading.querySelector(
            ".message-content"
        );

        renderMessageContent(
            responseBubble,
            "assistant",
            data.response
        );

        await loadConversations();

    } catch (error) {

        loading.querySelector(".message-content").textContent =
            `Error: ${error.message}. Check that the backend is running.`;

    } finally {

        sendButton.disabled = false;
        input.focus();
    }
}


// --------------------------------------------------
// Start a New Chat
// --------------------------------------------------

newChatButton.addEventListener("click", () => {

    conversationId = null;

    messages.innerHTML = "";

    welcome.style.display = "block";

    loadConversations();

    input.focus();
});


// --------------------------------------------------
// Form Submission
// --------------------------------------------------

form.addEventListener("submit", (event) => {

    event.preventDefault();

    sendMessage(input.value);
});


// --------------------------------------------------
// Textarea Auto Resize
// --------------------------------------------------

input.addEventListener("input", () => {

    input.style.height = "auto";

    input.style.height = `${input.scrollHeight}px`;
});


// --------------------------------------------------
// Enter Key Handling
// --------------------------------------------------

input.addEventListener("keydown", (event) => {

    if (event.key === "Enter" && !event.shiftKey) {

        event.preventDefault();

        form.requestSubmit();
    }
});


// --------------------------------------------------
// Suggested Prompts
// --------------------------------------------------

document.querySelectorAll(".suggestion").forEach((button) => {

    button.addEventListener("click", () => {

        sendMessage(button.dataset.message);
    });
});


// --------------------------------------------------
// Initialize Application
// --------------------------------------------------

loadConversations();
