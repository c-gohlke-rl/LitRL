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
  videoEnvs: string[];
}

const Menu: React.FC<MenuProps> = ({ videoEnvs }) => {
  const location = useLocation();
  const appPages = getAppPages([...videoEnvs, "ConnectFour"]);

  return (
    <IonMenu type="overlay" id="ion-menu">
      <IonContent>
        <IonList id="inbox-list">
          <IonListHeader>LitRL Demo</IonListHeader>
          <IonNote>
            <a href="https://github.com/c-gohlke/LitRL">Github</a>
          </IonNote>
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
        </IonList>
      </IonContent>
    </IonMenu>
  );
};

export default Menu;
