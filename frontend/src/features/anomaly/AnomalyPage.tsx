import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { useState } from "react";

import { AnomalyInbox } from "./AnomalyInbox";

export default function AnomalyPage() {
  const [client] = useState(
    () =>
      new QueryClient({
        defaultOptions: {
          queries: { refetchOnWindowFocus: false },
        },
      }),
  );
  return (
    <QueryClientProvider client={client}>
      <AnomalyInbox />
    </QueryClientProvider>
  );
}
