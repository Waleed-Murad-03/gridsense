// Entry point of the forecast feature.
// The app has no shared QueryClientProvider yet, so the feature brings its own query cache.
// When the app shell gets one, remove this wrapper and render <ForecastExplorer /> directly.
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { useState } from "react";

import { ForecastExplorer } from "./ForecastExplorer";

export function ForecastPage() {
  const [client] = useState(() => new QueryClient({ defaultOptions: { queries: { refetchOnWindowFocus: false } } }));
  return (
    <QueryClientProvider client={client}>
      <ForecastExplorer />
    </QueryClientProvider>
  );
}

export default ForecastPage;
