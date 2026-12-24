import { useState, useEffect, useCallback, useRef } from 'react';

export interface SignBridgeMessage {
  type: 'translation' | 'heartbeat' | 'error' | 'status';
  payload: Record<string, any>;
  timestamp: number;
}

export interface UseWebSocketOptions {
  url: string;
  autoReconnect?: boolean;
  reconnectInterval?: number;
  maxRetries?: number;
  onMessage?: (message: SignBridgeMessage) => void;
  onError?: (error: Event) => void;
}

export interface WebSocketClientState {
  isConnected: boolean;
  isConnecting: boolean;
  error: string | null;
  lastMessage: SignBridgeMessage | null;
  retryCount: number;
}

export const useWebSocketClient = ({
  url,
  autoReconnect = true,
  reconnectInterval = 3000,
  maxRetries = 5,
  onMessage,
  onError,
}: UseWebSocketOptions) => {
  const [state, setState] = useState<WebSocketClientState>({
    isConnected: false,
    isConnecting: false,
    error: null,
    lastMessage: null,
    retryCount: 0,
  });

  const wsRef = useRef<WebSocket | null>(null);
  const retryTimeoutRef = useRef<NodeJS.Timeout | null>(null);
  const retriesRef = useRef(0);

  const disconnect = useCallback(() => {
    if (retryTimeoutRef.current) {
      clearTimeout(retryTimeoutRef.current);
      retryTimeoutRef.current = null;
    }
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    setState((prev) => ({
      ...prev,
      isConnected: false,
      isConnecting: false,
    }));
  }, []);

  const connect = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) return;

    setState((prev) => ({ ...prev, isConnecting: true, error: null }));

    try {
      const ws = new WebSocket(url);
      wsRef.current = ws;

      ws.onopen = () => {
        setState((prev) => ({
          ...prev,
          isConnected: true,
          isConnecting: false,
          error: null,
          retryCount: 0,
        }));
        retriesRef.current = 0;
      };

      ws.onmessage = (event) => {
        try {
          const message: SignBridgeMessage = JSON.parse(event.data);
          setState((prev) => ({ ...prev, lastMessage: message }));
          if (onMessage) {
            onMessage(message);
          }
        } catch (err) {
          console.error('Failed to parse WebSocket message:', err);
        }
      };

      ws.onerror = (event) => {
        setState((prev) => ({ ...prev, error: 'WebSocket encountered an error' }));
        if (onError) {
          onError(event);
        }
      };

      ws.onclose = () => {
        setState((prev) => ({
          ...prev,
          isConnected: false,
          isConnecting: false,
        }));

        if (autoReconnect && retriesRef.current < maxRetries) {
          retriesRef.current += 1;
          setState((prev) => ({ ...prev, retryCount: retriesRef.current }));
          retryTimeoutRef.current = setTimeout(() => {
            connect();
          }, reconnectInterval);
        } else if (retriesRef.current >= maxRetries) {
          setState((prev) => ({
            ...prev,
            error: 'Max reconnection attempts reached.',
          }));
        }
      };
    } catch (err: any) {
      setState((prev) => ({
        ...prev,
        isConnecting: false,
        error: err.message || 'Failed to establish connection',
      }));
    }
  }, [url, autoReconnect, maxRetries, reconnectInterval, onMessage, onError]);

  const sendMessage = useCallback((data: unknown) => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify(data));
      return true;
    }
    return false;
  }, []);

  useEffect(() => {
    connect();
    return () => {
      disconnect();
    };
  }, [connect, disconnect]);

  return {
    ...state,
    connect,
    disconnect,
    sendMessage,
  };
};
