import {
  IonButtons,
  IonContent,
  IonHeader,
  IonMenuButton,
  IonPage,
  IonText,
  IonTitle,
  IonToolbar,
} from "@ionic/react";
import { useParams } from "react-router";
import EnvContainer from "../components/EnvContainer";
import ConnectFour from "../games/connect4/components/game/Game";

interface HeaderProps {
  name: string;
}

const Header: React.FC<HeaderProps> = ({ name }) => {
  return (
    <IonHeader>
      <IonToolbar>
        <IonButtons slot="start">
          <IonMenuButton />
        </IonButtons>
        <IonTitle>{name}</IonTitle>
      </IonToolbar>
    </IonHeader>
  );
};

const Header2: React.FC<HeaderProps> = ({ name }) => {
  return (
    <IonHeader collapse="condense">
      <IonToolbar>
        <IonTitle size="large">{name}</IonTitle>
      </IonToolbar>
    </IonHeader>
  );
};

interface PageContainerProps {
  name: string;
  Container: React.FC<any>;
}

const PageContainer: React.FC<PageContainerProps> = ({ name, Container }) => {
  return (
    <IonPage>
      <Header name={name} />
      <IonContent fullscreen>
        <Header2 name={name} />
        <Container name={name} />
      </IonContent>
    </IonPage>
  );
};

const VideoEnvsFailed: React.FC = () => {
  return (
    <IonText color="danger">
      <p className="ion-padding">Could not load the list of videos.</p>
    </IonText>
  );
};

const VideoEnvsLoading: React.FC = () => {
  return (
    <IonText color="medium">
      <p className="ion-padding">Loading…</p>
    </IonText>
  );
};

const NotFound: React.FC = () => {
  return (
    <IonText color="danger">
      <p className="ion-padding">Page not found.</p>
    </IonText>
  );
};

interface PageProps {
  videoEnvs: string[] | null; // null until the backend has answered
  videoEnvsFailed: boolean;
}

const Page: React.FC<PageProps> = ({ videoEnvs, videoEnvsFailed }) => {
  const { name } = useParams<{ name: string }>();
  if (name == "ConnectFour") {
    return <PageContainer name={name} Container={ConnectFour} />;
  } else if (videoEnvsFailed) {
    return <PageContainer name={name} Container={VideoEnvsFailed} />;
  } else if (videoEnvs === null) {
    return <PageContainer name={name} Container={VideoEnvsLoading} />;
  } else if (videoEnvs.includes(name)) {
    return <PageContainer name={name} Container={EnvContainer} />;
  } else {
    return <PageContainer name={name} Container={NotFound} />;
  }
};

export default Page;
