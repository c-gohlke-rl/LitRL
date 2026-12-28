import {
  IonApp,
  IonRouterOutlet,
  IonSplitPane,
  setupIonicReact,
} from "@ionic/react";
import { IonReactRouter } from "@ionic/react-router";
import { Redirect, Route } from "react-router-dom";
import { useEffect, useState } from "react";
import axios from "axios";
import Menu from "./components/Menu";
import Page from "./pages/Page";
/* Core CSS required for Ionic components to work properly */
import "@ionic/react/css/core.css";

/* Basic CSS for apps built with Ionic */
import "@ionic/react/css/normalize.css";
import "@ionic/react/css/structure.css";
import "@ionic/react/css/typography.css";

/* Optional CSS utils that can be commented out */
import "@ionic/react/css/padding.css";
import "@ionic/react/css/float-elements.css";
import "@ionic/react/css/text-alignment.css";
import "@ionic/react/css/text-transformation.css";
import "@ionic/react/css/flex-utils.css";
import "@ionic/react/css/display.css";

/* Theme variables */
import "./theme/variables.css";

setupIonicReact();

const apiUrl = import.meta.env.VITE_API_URL; // "https://c-gohlke-litrl-inference.hf.space" or "http://0.0.0.0:7860"

const App: React.FC = () => {
  const [videoEnvs, setVideoEnvs] = useState<string[] | null>(null);
  const [videoEnvsFailed, setVideoEnvsFailed] = useState(false);

  useEffect(() => {
    axios
      .get<string[]>(apiUrl + "/video_environments")
      .then((response) => setVideoEnvs(response.data))
      .catch(() => setVideoEnvsFailed(true));
  }, []);

  return (
    <IonApp>
      <IonReactRouter>
        <IonSplitPane contentId="main">
          <Menu videoEnvs={videoEnvs ?? []} videoEnvsFailed={videoEnvsFailed} />
          <IonRouterOutlet id="main">
            <Route path="/" exact={true}>
              <Redirect to="/folder/ConnectFour" />
            </Route>
            <Route path="/folder/:name" exact={true}>
              <Page videoEnvs={videoEnvs} videoEnvsFailed={videoEnvsFailed} />
            </Route>
          </IonRouterOutlet>
        </IonSplitPane>
      </IonReactRouter>
    </IonApp>
  );
};

export default App;
