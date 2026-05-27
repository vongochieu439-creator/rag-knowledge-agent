// RAG Agent Web UI 前端逻辑

const chatMessages = document.getElementById('chatMessages');
const userInput = document.getElementById('userInput');
const sendBtn = document.getElementById('sendBtn');
const fileInput = document.getElementById('fileInput');
const toast = document.getElementById('toast');

// 自动调整输入框高度
userInput.addEventListener('input', () => {
    userInput.style.height = 'auto';
    userInput.style.height = Math.min(userInput.scrollHeight, 120) + 'px';
});

// Enter 发送，Shift+Enter 换行
userInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
    }
});

// 文件上传
fileInput.addEventListener('change', async (e) => {
    const files = e.target.files;
    if (!files.length) return;

    const formData = new FormData();
    for (const file of files) {
        formData.append('file', file);
    }

    showToast('正在上传并导入...', 'success');

    try {
        const resp = await fetch('/api/ingest', {
            method: 'POST',
            body: formData,
        });
        const data = await resp.json();
        if (data.error) {
            showToast(data.error, 'error');
        } else {
            showToast(data.results ? data.results.join('\n') : '导入成功', 'success');
            refreshStats();
        }
    } catch (err) {
        showToast('上传失败: ' + err.message, 'error');
    }

    fileInput.value = '';
});

// 初始化
refreshStats();

// 刷新知识库统计
async function refreshStats() {
    try {
        const resp = await fetch('/api/stats');
        const stats = await resp.json();
        const statsBox = document.getElementById('stats');
        statsBox.innerHTML = `
            <div>文档块数: <strong>${stats.total_chunks}</strong></div>
            <div>集合名: ${stats.collection_name}</div>
        `;
    } catch (err) {
        document.getElementById('stats').textContent = '加载失败';
    }
}

// 发送消息
async function sendMessage() {
    const query = userInput.value.trim();
    if (!query) return;

    // 清除欢迎页
    const welcome = chatMessages.querySelector('.welcome');
    if (welcome) welcome.remove();

    // 显示用户消息
    appendMessage('user', query);
    userInput.value = '';
    userInput.style.height = 'auto';

    // 显示加载状态
    const loadingEl = appendMessage('assistant', '正在检索知识库并生成回答...');
    sendBtn.disabled = true;

    try {
        const resp = await fetch('/api/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ query }),
        });
        const data = await resp.json();

        if (data.error) {
            loadingEl.querySelector('.bubble').textContent = '错误: ' + data.error;
        } else {
            loadingEl.querySelector('.bubble').textContent = data.answer;
        }
    } catch (err) {
        loadingEl.querySelector('.bubble').textContent = '请求失败: ' + err.message;
    }

    sendBtn.disabled = false;
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

// 快速提问
function quickAsk(query) {
    userInput.value = query;
    sendMessage();
}

// 导入网页
async function ingestUrl() {
    const urlInput = document.getElementById('urlInput');
    const url = urlInput.value.trim();
    if (!url) return;

    showToast('正在导入网页...', 'success');

    try {
        const resp = await fetch('/api/ingest-url', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ url }),
        });
        const data = await resp.json();
        if (data.error) {
            showToast(data.error, 'error');
        } else {
            showToast(data.result || '导入成功', 'success');
            urlInput.value = '';
            refreshStats();
        }
    } catch (err) {
        showToast('导入失败: ' + err.message, 'error');
    }
}

// 清空对话
async function resetChat() {
    try {
        await fetch('/api/reset', { method: 'POST' });
        chatMessages.innerHTML = `
            <div class="welcome">
                <h2>RAG 知识库问答 Agent</h2>
                <p>上传文档到知识库，然后开始提问。</p>
                <div class="quick-actions">
                    <button class="chip" onclick="quickAsk('这个知识库包含什么内容？')">知识库包含什么？</button>
                    <button class="chip" onclick="quickAsk('请总结一下主要信息')">总结主要信息</button>
                </div>
            </div>
        `;
        showToast('对话已清空', 'success');
    } catch (err) {
        showToast('操作失败', 'error');
    }
}

// 清空知识库（需要确认）
async function clearKnowledgeBase() {
    if (!confirm('确定要清空知识库吗？此操作不可恢复。')) return;
    try {
        const resp = await fetch('/api/clear', { method: 'POST' });
        const data = await resp.json();
        if (data.error) {
            showToast(data.error, 'error');
        } else {
            showToast(data.message || '知识库已清空', 'success');
            refreshStats();
        }
    } catch (err) {
        showToast('清空失败: ' + err.message, 'error');
    }
}

// 添加消息到聊天区
function appendMessage(role, content) {
    const div = document.createElement('div');
    div.className = `message ${role}`;
    div.innerHTML = `
        <div class="label">${role === 'user' ? '你' : 'RAG Agent'}</div>
        <div class="bubble">${escapeHtml(content)}</div>
    `;
    chatMessages.appendChild(div);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    return div;
}

// HTML 转义
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// Toast 提示
function showToast(msg, type = 'success') {
    toast.textContent = msg;
    toast.className = `toast ${type} show`;
    setTimeout(() => {
        toast.className = 'toast';
    }, 3000);
}
