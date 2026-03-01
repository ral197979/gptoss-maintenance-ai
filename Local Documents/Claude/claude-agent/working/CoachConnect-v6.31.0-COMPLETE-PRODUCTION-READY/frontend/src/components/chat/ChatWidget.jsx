/**
 * ChatWidget - AI Customer Support
 * CoachConnect v6.0.0
 */

import React, { useState, useEffect, useRef } from 'react';
import { MessageCircle, X, Send, Loader, Star } from 'lucide-react';
import chatbotAPI from '../../services/chatbotAPI';

const ChatWidget = () => {
  const [isOpen, setIsOpen] = useState(false);
  const [sessionId, setSessionId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [inputMessage, setInputMessage] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [showRating, setShowRating] = useState(false);
  const [rating, setRating] = useState(0);
  const messagesEndRef = useRef(null);
  const inputRef = useRef(null);

  useEffect(() => { messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' }); }, [messages]);
  useEffect(() => { if (isOpen && inputRef.current) inputRef.current.focus(); }, [isOpen]);

  const startSession = async () => {
    try {
      const result = await chatbotAPI.startSession('en', { page: window.location.pathname });
      setSessionId(result.session_id);
      setMessages([{
        role: 'assistant',
        content: "Hi! I'm your CoachConnect AI assistant. How can I help you today?",
        created_at: new Date().toISOString()
      }]);
    } catch (error) { console.error('Failed to start chat session:', error); }
  };

  const handleOpen = () => { setIsOpen(true); if (!sessionId) startSession(); };
  const handleClose = () => { messages.length > 1 ? setShowRating(true) : setIsOpen(false); };

  const handleSendMessage = async () => {
    if (!inputMessage.trim() || isLoading) return;
    const userMessage = { role: 'user', content: inputMessage, created_at: new Date().toISOString() };
    setMessages(prev => [...prev, userMessage]);
    setInputMessage('');
    setIsLoading(true);
    try {
      const result = await chatbotAPI.sendMessage(sessionId, inputMessage);
      setMessages(prev => [...prev, { ...result.message, suggestions: result.suggestions }]);
    } catch (error) {
      setMessages(prev => [...prev, { role: 'assistant', content: "I'm having trouble responding. Please try again.", created_at: new Date().toISOString(), is_error: true }]);
    } finally { setIsLoading(false); }
  };

  const handleKeyPress = (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); handleSendMessage(); } };
  const submitRating = async () => { try { await chatbotAPI.closeSession(sessionId, rating); } catch (e) {} finally { setIsOpen(false); setShowRating(false); setMessages([]); setSessionId(null); } };

  if (showRating) {
    return (
      <div className="fixed bottom-24 right-6 z-50">
        <div className="bg-white dark:bg-gray-800 rounded-lg shadow-2xl p-6 w-80">
          <h3 className="text-lg font-semibold mb-4">Rate Your Experience</h3>
          <div className="flex justify-center gap-2 mb-4">
            {[1, 2, 3, 4, 5].map((star) => (
              <button key={star} onClick={() => setRating(star)} className="transition-transform hover:scale-110">
                <Star className={`w-8 h-8 ${star <= rating ? 'fill-yellow-400 text-yellow-400' : 'text-gray-300'}`} />
              </button>
            ))}
          </div>
          <div className="flex gap-2">
            <button onClick={() => { setShowRating(false); setIsOpen(false); }} className="flex-1 px-4 py-2 border rounded-lg">Skip</button>
            <button onClick={submitRating} disabled={rating === 0} className="flex-1 px-4 py-2 bg-blue-500 text-white rounded-lg disabled:opacity-50">Submit</button>
          </div>
        </div>
      </div>
    );
  }

  return (
    <>
      {!isOpen && (
        <button onClick={handleOpen} className="fixed bottom-6 right-6 z-50 w-14 h-14 bg-blue-500 hover:bg-blue-600 text-white rounded-full shadow-lg flex items-center justify-center transition-transform hover:scale-110">
          <MessageCircle className="w-6 h-6" />
        </button>
      )}
      {isOpen && (
        <div className="fixed bottom-6 right-6 z-50 w-96 h-[32rem] bg-white dark:bg-gray-800 rounded-lg shadow-2xl flex flex-col">
          <div className="flex items-center justify-between p-4 border-b bg-blue-500 text-white rounded-t-lg">
            <div className="flex items-center gap-2"><div className="w-3 h-3 bg-green-400 rounded-full"></div><span className="font-semibold">CoachConnect AI</span></div>
            <button onClick={handleClose} className="p-1 hover:bg-blue-600 rounded"><X className="w-5 h-5" /></button>
          </div>
          <div className="flex-1 overflow-y-auto p-4 space-y-4">
            {messages.map((message, index) => (
              <div key={index}>
                <div className={`flex ${message.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                  <div className={`max-w-[80%] rounded-lg px-4 py-2 ${message.role === 'user' ? 'bg-blue-500 text-white' : 'bg-gray-100 dark:bg-gray-700'}`}>
                    <p className="text-sm whitespace-pre-wrap">{message.content}</p>
                  </div>
                </div>
                {message.suggestions && message.suggestions.length > 0 && (
                  <div className="mt-2 flex flex-wrap gap-2">
                    {message.suggestions.map((s, idx) => (
                      <button key={idx} onClick={() => window.location.href = s.action} className="px-3 py-1 text-xs border rounded-full hover:bg-gray-50">{s.text}</button>
                    ))}
                  </div>
                )}
              </div>
            ))}
            {isLoading && <div className="flex justify-start"><div className="bg-gray-100 dark:bg-gray-700 rounded-lg px-4 py-2"><Loader className="w-5 h-5 animate-spin" /></div></div>}
            <div ref={messagesEndRef} />
          </div>
          <div className="p-4 border-t">
            <div className="flex gap-2">
              <input ref={inputRef} type="text" value={inputMessage} onChange={(e) => setInputMessage(e.target.value)} onKeyPress={handleKeyPress} placeholder="Type your message..." className="flex-1 px-4 py-2 border rounded-lg focus:ring-2 focus:ring-blue-500 bg-white dark:bg-gray-700" disabled={isLoading} />
              <button onClick={handleSendMessage} disabled={!inputMessage.trim() || isLoading} className="px-4 py-2 bg-blue-500 text-white rounded-lg disabled:opacity-50"><Send className="w-5 h-5" /></button>
            </div>
          </div>
        </div>
      )}
    </>
  );
};

export default ChatWidget;
