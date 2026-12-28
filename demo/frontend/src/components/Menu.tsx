import {
  IonContent,
  IonIcon,
  IonItem,
  IonLabel,
  IonList,
  IonListHeader,
  IonMenu,
  IonMenuToggle,
  IonNote,
} from "@ionic/react";

import { useLocation } from "react-router-dom";
import { heartOutline, heartSharp } from "ionicons/icons";
import "./Menu.css";

interface AppPage {
  url: string;
  iosIcon: string;
  mdIcon: string;
  title: string;
}

function getAppPages(environments: string[]): AppPage[] {
  return environments.map((env) => {
    return {
      title: env,
      url: "/folder/" + env,
      iosIcon: heartOutline,
      mdIcon: heartSharp,
    };
  });
}

interface MenuProps {
  videoEnvs: string[] | null; // null until the backend has answered
  videoEnvsFailed: boolean;
}

const Menu: React.FC<MenuProps> = ({ videoEnvs, videoEnvsFailed }) => {
  const location = useLocation();
  const appPages = getAppPages([...(videoEnvs ?? []), "ConnectFour"]);

  return (
    <IonMenu contentId="main" type="overlay" id="ion-menu">
      <IonContent>
        <IonList id="inbox-list">
          <IonListHeader>LitRL Demo</IonListHeader>
          <IonNote>
            <a href="https://github.com/c-gohlke/LitRL">Github</a>
          </IonNote>
          {videoEnvs === null && !videoEnvsFailed && (
            <IonItem lines="none">
              <IonLabel color="medium">Loading videos…</IonLabel>
            </IonItem>
          )}
          {appPages.map((appPage) => {
            return (
              <IonMenuToggle key={appPage.url} autoHide={false}>
                <IonItem
                  className={
                    location.pathname === appPage.url ? "selected" : ""
                  }
                  routerLink={appPage.url}
                  routerDirection="none"
                  lines="none"
                  detail={false}
                >
                  <IonIcon
                    aria-hidden="true"
                    slot="start"
                    ios={appPage.iosIcon}
                    md={appPage.mdIcon}
                  />
                  <IonLabel>{appPage.title}</IonLabel>
                </IonItem>
              </IonMenuToggle>
            );
          })}
          {videoEnvsFailed && (
            <IonItem lines="none">
              <IonLabel color="danger" className="ion-text-wrap">
                Could not load the list of videos.
              </IonLabel>
            </IonItem>
          )}
        </IonList>
      </IonContent>
    </IonMenu>
  );
};

export default Menu;
