import React, { useState, useEffect, useCallback } from 'react';
import Sidebar from './components/Sidebar';
import Header from './components/Header';
import ErrorBoundary from './components/ErrorBoundary';
import Overview from './pages/Overview';
import DatasetValidation from './pages/DatasetValidation';
import ModelTraining from './pages/ModelTraining';
import BatchSimulation from './pages/BatchSimulation';
import { checkHealth, getModelStatus, getSampleSummary } from './services/api';

/**
 * Resolves active view from location hash or pathname, defaulting to 'overview'.
 */
function getRouteFromLocation() {
  const hash = window.location.hash.replace(/^#\/?/, '').toLowerCase().trim();
  if (hash === 'dataset' || hash === 'dataset-validation') return 'dataset';
  if (hash === 'training' || hash === 'model-training') return 'training';
  if (hash === 'batches' || hash === 'batch-simulation') return 'batches';
  if (hash === 'overview') return 'overview';

  const path = window.location.pathname.replace(/^\//, '').toLowerCase().trim();
  if (path === 'dataset' || path === 'dataset-validation') return 'dataset';
  if (path === 'training' || path === 'model-training') return 'training';
  if (path === 'batches' || path === 'batch-simulation') return 'batches';

  return 'overview';
}

export default function App() {
  const [currentView, setCurrentView] = useState(getRouteFromLocation);
  const [backendHealthy, setBackendHealthy] = useState(false);
  const [modelStatus, setModelStatus] = useState(null);
  const [datasetSummary, setDatasetSummary] = useState(null);
  const [latestRun, setLatestRun] = useState(null);
  const [activeDatasetFile, setActiveDatasetFile] = useState(null);
  const [isRefreshing, setIsRefreshing] = useState(false);

  // Sync state when browser back/forward or hash changes
  useEffect(() => {
    const handleLocationChange = () => {
      const resolved = getRouteFromLocation();
      setCurrentView(resolved);
    };

    window.addEventListener('hashchange', handleLocationChange);
    window.addEventListener('popstate', handleLocationChange);
    return () => {
      window.removeEventListener('hashchange', handleLocationChange);
      window.removeEventListener('popstate', handleLocationChange);
    };
  }, []);

  const handleNavigate = (view) => {
    setCurrentView(view);
    if (window.location.hash !== `#/${view}`) {
      window.location.hash = `#/${view}`;
    }
  };

  const refreshSystemStatus = useCallback(async () => {
    setIsRefreshing(true);
    try {
      const isHealthy = await checkHealth();
      setBackendHealthy(Boolean(isHealthy));

      if (isHealthy) {
        try {
          const status = await getModelStatus();
          setModelStatus(status);
        } catch (e) {
          console.warn('Failed to fetch model status:', e);
        }

        try {
          if (!datasetSummary && !activeDatasetFile) {
            const summary = await getSampleSummary();
            setDatasetSummary(summary);
          }
        } catch (e) {
          console.warn('Failed to fetch sample summary:', e);
        }
      }
    } catch {
      setBackendHealthy(false);
    } finally {
      setIsRefreshing(false);
    }
  }, [datasetSummary, activeDatasetFile]);

  // Initial check on mount
  useEffect(() => {
    refreshSystemStatus();
  }, [refreshSystemStatus]);

  const getHeaderTitle = () => {
    switch (currentView) {
      case 'dataset':
        return 'Dataset & Validation';
      case 'training':
        return 'Model Training';
      case 'batches':
        return 'Chronological Batch Simulation';
      case 'overview':
      default:
        return 'Overview';
    }
  };

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-[#EAF0F7] text-[#14213D] antialiased font-sans">
      {/* Left Pale Neumorphic Sidebar */}
      <Sidebar
        currentView={currentView}
        onNavigate={handleNavigate}
        backendHealthy={backendHealthy}
        modelStatus={modelStatus}
      />

      {/* Main Content Area */}
      <div className="flex flex-1 flex-col overflow-hidden">
        <Header
          title={getHeaderTitle()}
          onRefresh={refreshSystemStatus}
          isRefreshing={isRefreshing}
          backendHealthy={backendHealthy}
        />

        <main className="flex-1 overflow-y-auto px-8 pb-8 pt-4">
          <div className="mx-auto max-w-7xl">
            <ErrorBoundary>
              {currentView === 'overview' && (
                <Overview
                  backendHealthy={backendHealthy}
                  modelStatus={modelStatus}
                  datasetSummary={datasetSummary}
                  latestRun={latestRun}
                  onNavigate={handleNavigate}
                />
              )}

              {currentView === 'dataset' && (
                <DatasetValidation
                  onDatasetReady={(summary, file) => {
                    setDatasetSummary(summary);
                    setActiveDatasetFile(file || null);
                  }}
                />
              )}

              {currentView === 'training' && (
                <ModelTraining
                  datasetSummary={datasetSummary}
                  modelStatus={modelStatus}
                  onModelStatusUpdate={setModelStatus}
                  onTrainingSuccess={(runResult) => setLatestRun(runResult)}
                  activeDatasetFile={activeDatasetFile}
                  onNavigate={handleNavigate}
                />
              )}

              {currentView === 'batches' && (
                <BatchSimulation
                  modelStatus={modelStatus}
                  onNavigate={handleNavigate}
                />
              )}
            </ErrorBoundary>
          </div>
        </main>
      </div>
    </div>
  );
}
